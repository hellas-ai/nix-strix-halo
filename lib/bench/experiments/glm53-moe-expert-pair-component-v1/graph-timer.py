"""Captured external-event topology and repeat16 replay bookkeeping; no import-time HIP calls."""
import collections
import ctypes
import math
import os

class Unsupported(RuntimeError):
    pass

def validate_chain(nodes,edges,start_handle,end_handle,kernels):
    """Validate actual HIP topology and event-object identity, not capture intent."""
    expected={7:2,0:kernels} if kernels else {7:2}
    if collections.Counter(t for t,h in nodes.values())!=expected:
        raise Unsupported('Unexpected captured node types')
    starts=[n for n,(t,h) in nodes.items() if t==7 and h==start_handle];ends=[n for n,(t,h) in nodes.items() if t==7 and h==end_handle]
    if len(starts)!=1 or len(ends)!=1 or starts==ends:raise Unsupported('Captured event handles do not match retained pair')
    if len(edges)!=len(nodes)-1 or any(a not in nodes or b not in nodes for a,b in edges):raise Unsupported('Unexpected captured edges')
    next_nodes=collections.defaultdict(list);incoming=collections.Counter()
    for a,b in edges:next_nodes[a].append(b);incoming[b]+=1
    path=[starts[0]]
    while path[-1]!=ends[0]:
        children=next_nodes[path[-1]]
        if len(children)!=1 or children[0] in path:raise Unsupported('Captured event/kernel chain is not linear')
        path.append(children[0])
    if len(path)!=len(nodes) or incoming[starts[0]]!=0 or next_nodes[ends[0]] or any(incoming[n]!=1 for n in path[1:]):raise Unsupported('Captured event/kernel dependency mismatch')
    if [nodes[n][0] for n in path]!=[7]+[0]*kernels+[7]:raise Unsupported('Events do not bracket exact kernel count')
    return dict(node_count=len(nodes),event_record_nodes=2,kernel_nodes=kernels,edges=len(edges),retained_event_handles_match=True,linear_event_kernel_event_chain=True)

class HIPGraphAPI:
    def __init__(self, library):
        # Refuse a second/different runtime; this exact library must already be
        # mapped by initialized Torch. No API call is made during prepare/import.
        try:self.lib=ctypes.CDLL(str(library),mode=os.RTLD_LOCAL|os.RTLD_NOLOAD)
        except OSError as error:raise Unsupported('Pinned HIP runtime is not already loaded') from error
        signatures={'hipGraphGetNodes':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_size_t)],
                    'hipGraphGetEdges':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_size_t)],
                    'hipGraphNodeGetType':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int)],
                    'hipGraphEventRecordNodeGetEvent':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p)]}
        try:
            for name,args in signatures.items():f=getattr(self.lib,name);f.argtypes=args;f.restype=ctypes.c_int
        except AttributeError as error:raise Unsupported('Pinned HIP graph inspection API unavailable') from error
    def call(self,name,*args):
        code=getattr(self.lib,name)(*args)
        if code!=0:raise Unsupported('HIP graph API status '+name+'='+str(code))
    def inspect(self,graph,start,end,kernels):
        handle=graph.raw_cuda_graph();count=ctypes.c_size_t();self.call('hipGraphGetNodes',handle,None,ctypes.byref(count))
        if count.value!=kernels+2 or count.value>34:raise Unsupported('Unexpected graph node count')
        array=(ctypes.c_void_p*count.value)();self.call('hipGraphGetNodes',handle,array,ctypes.byref(count));nodes={}
        for node in array:
            kind=ctypes.c_int();self.call('hipGraphNodeGetType',node,ctypes.byref(kind));event=ctypes.c_void_p()
            if kind.value==7:self.call('hipGraphEventRecordNodeGetEvent',node,ctypes.byref(event))
            nodes[node]=(kind.value,event.value)
        n=ctypes.c_size_t();self.call('hipGraphGetEdges',handle,None,None,ctypes.byref(n))
        if n.value!=len(nodes)-1:raise Unsupported('Unexpected graph edge count')
        a=(ctypes.c_void_p*n.value)();b=(ctypes.c_void_p*n.value)();self.call('hipGraphGetEdges',handle,a,b,ctypes.byref(n))
        return validate_chain(nodes,list(zip(a,b)),int(start.cuda_event),int(end.cuda_event),kernels)

class RepetitionGraph:
    def __init__(self, torch, api, job, pressure, repeat_count, kernels_per_call=1):
        assert type(repeat_count) is int and repeat_count in (0, 16), "GRAPH_REPEAT_COUNT"
        assert type(kernels_per_call) is int and kernels_per_call in (1, 2), "KERNELS_PER_CALL"
        assert callable(job) and callable(pressure), "GRAPH_CALLABLE"
        self.closed = False
        self.graph = None
        self.start = torch.cuda.Event(enable_timing=True, external=True)
        self.end = torch.cuda.Event(enable_timing=True, external=True)
        self.repeat_count = repeat_count
        try:
            # Initialize retained event handles outside capture with a different
            # timestamp window. Captured record nodes must overwrite it.
            self.start.record(); pressure(); self.end.record(); self.end.synchronize()
            self.pre_capture_microseconds = float(self.start.elapsed_time(self.end)) * 1000
            assert math.isfinite(self.pre_capture_microseconds) and self.pre_capture_microseconds > 0, "PRE_CAPTURE_EVENT_DOMAIN"
            self.graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.graph):
                self.start.record()
                for _ in range(repeat_count):
                    job()
                self.end.record()
            self.topology = api.inspect(self.graph, self.start, self.end, repeat_count * kernels_per_call)
            self.graph.instantiate()
            self.first_replay = self.sample()
            assert self.first_replay["graph_microseconds"] != self.pre_capture_microseconds, "STALE_CAPTURED_EVENT_TIMESTAMP"
        except BaseException:
            self.reset()
            raise

    def sample(self):
        assert not self.closed and self.graph is not None, "GRAPH_CLOSED"
        self.graph.replay(); self.end.synchronize()
        assert self.start.query() and self.end.query(), "GRAPH_EVENTS_INCOMPLETE"
        whole = float(self.start.elapsed_time(self.end)) * 1000
        assert math.isfinite(whole) and whole >= 0 and (self.repeat_count == 0 or whole > 0), "GRAPH_EVENT_DURATION_DOMAIN"
        # Consume before any replay may reuse the retained event pair.
        return {"graph_microseconds": whole, "repeat_count": self.repeat_count,
                "kernel_average_microseconds": whole / 16 if self.repeat_count else None}

    def reset(self):
        if not self.closed:
            self.closed = True
            if self.graph is not None:
                self.graph.reset()
