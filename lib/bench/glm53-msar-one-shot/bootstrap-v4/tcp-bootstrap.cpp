// Host-only discriminator for the exact installed MSCCL++ TcpBootstrap.
// No Communicator, Endpoint, ibverbs, GPU allocation or collective kernel.
#include <mscclpp/core.hpp>
#include <mscclpp/errors.hpp>
#include <hsa/hsa.h>
#include <dlfcn.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

static std::atomic<int> rank_id{-1}, instance_id{-1}, phase_id{0}, peer_id{-1};
static std::atomic<unsigned> sequence{0};
static constexpr unsigned kRecordLimit = 4096;
static unsigned next_sequence() {
  unsigned n=sequence.fetch_add(1); if(n>=kRecordLimit)_exit(93); return n;
}
static thread_local int retry_fd=-1;
static thread_local bool retry_socket=false;
static void emit(int edge, int error_class=0, int error_code=0, int literal=0) {
  char b[320];
  int n=std::snprintf(b,sizeof(b),
    "{\"event\":\"step\",\"rank\":%d,\"seq\":%u,\"instance\":%d,\"phase\":%d,"
    "\"peer\":%d,\"edge\":%d,\"error_class\":%d,\"error_code\":%d,\"literal\":%d}\n",
    rank_id.load(),next_sequence(),instance_id.load(),phase_id.load(),peer_id.load(),
    edge,error_class,error_code,literal);
  if(n>0 && n<(int)sizeof(b)) (void)::write(STDOUT_FILENO,b,n);
}

// Forward the original libc call and preserve its exact return and errno.
// Do not inspect SO_ERROR separately: that read could clear the socket error.
extern "C" int poll(struct pollfd* fds,nfds_t nfds,int timeout) {
  using Fn=int(*)(struct pollfd*,nfds_t,int);
  static Fn original=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"poll"));
  if(!original) _exit(91);
  int result=original(fds,nfds,timeout),saved=errno;
  if(rank_id.load()>=0 && nfds==1 && (fds[0].events&POLLOUT) &&
      (result<0 || (result==1 && !(fds[0].revents&POLLOUT)))) {
    char b[320];
    int n=std::snprintf(b,sizeof(b),
      "{\"event\":\"poll\",\"rank\":%d,\"seq\":%u,\"instance\":%d,\"phase\":%d,"
      "\"peer\":%d,\"fd\":%d,\"rc\":%d,\"events\":%u,\"revents\":%u,\"errno\":%d}\n",
      rank_id.load(),next_sequence(),instance_id.load(),phase_id.load(),peer_id.load(),
      fds[0].fd,result,(unsigned)(unsigned short)fds[0].events,
      (unsigned)(unsigned short)fds[0].revents,result<0?saved:0);
    if(n>0 && n<(int)sizeof(b)) (void)::write(STDOUT_FILENO,b,n);
  }
  errno=saved; return result;
}

// Observe the library's original SO_ERROR read; never issue a second read.
// Forward every libc argument/result and restore errno after numeric output.
extern "C" int getsockopt(int fd,int level,int option,void* value,socklen_t* length) {
  using Fn=int(*)(int,int,int,void*,socklen_t*);
  static Fn original=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"getsockopt"));
  if(!original)_exit(91);
  int result=original(fd,level,option,value,length),saved=errno;
  if(rank_id.load()>=0 && level==SOL_SOCKET && option==SO_ERROR) {
    bool valid=result==0 && value && length && *length>=sizeof(int);
    int error=valid?*static_cast<int*>(value):-1;
    if(valid && (error==ECONNREFUSED || error==ETIMEDOUT)) retry_fd=fd;
    char b[320];
    int n=std::snprintf(b,sizeof(b),
      "{\"event\":\"so_error\",\"rank\":%d,\"seq\":%u,\"instance\":%d,\"phase\":%d,"
      "\"peer\":%d,\"fd\":%d,\"rc\":%d,\"errno\":%d,\"valid\":%s,\"so_error\":%d}\n",
      rank_id.load(),next_sequence(),instance_id.load(),phase_id.load(),peer_id.load(),
      fd,result,result<0?saved:0,valid?"true":"false",error);
    if(n>0 && n<(int)sizeof(b)) (void)::write(STDOUT_FILENO,b,n);
  }
  errno=saved;return result;
}
static void emit_retry(int stage,int fd,int result,int saved,int domain=0,int type=0,int protocol=0) {
  char b[320];
  int n=std::snprintf(b,sizeof(b),
    "{\"event\":\"retry\",\"rank\":%d,\"seq\":%u,\"instance\":%d,\"phase\":%d,"
    "\"peer\":%d,\"stage\":%d,\"fd\":%d,\"rc\":%d,\"errno\":%d,"
    "\"domain\":%d,\"type\":%d,\"protocol\":%d}\n",
    rank_id.load(),next_sequence(),instance_id.load(),phase_id.load(),peer_id.load(),
    stage,fd,result,result<0?saved:0,domain,type,protocol);
  if(n>0 && n<(int)sizeof(b)) (void)::write(STDOUT_FILENO,b,n);
}
// Thread-local association records the actual close/recreation after a
// source-known retryable SO_ERROR. It does not infer its initiating cause.
extern "C" int close(int fd) {
  using Fn=int(*)(int);static Fn original=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"close"));
  if(!original)_exit(91);
  int result=original(fd),saved=errno;
  if(rank_id.load()>=0 && retry_fd>=0 && fd==retry_fd) {
    retry_fd=-1;retry_socket=true;emit_retry(1,fd,result,saved);
  }
  errno=saved;return result;
}
extern "C" int socket(int domain,int type,int protocol) {
  using Fn=int(*)(int,int,int);static Fn original=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"socket"));
  if(!original)_exit(91);
  int result=original(domain,type,protocol),saved=errno;
  if(rank_id.load()>=0 && retry_socket) {
    retry_socket=false;emit_retry(2,-1,result,saved,domain,type,protocol);
  }
  errno=saved;return result;
}

// Fail before common runtime initialization/allocation APIs if a supposedly
// host-only path attempts them. Fat-binary registration is not intercepted.
[[noreturn]] static void blocked(int api) { phase_id=9;emit(2,5,api,90);_exit(92); }
extern "C" hipError_t hipInit(unsigned) { blocked(1); }
extern "C" hipError_t hipSetDevice(int) { blocked(2); }
extern "C" hipError_t hipGetDevice(int*) { blocked(3); }
extern "C" hipError_t hipGetDeviceCount(int*) { blocked(4); }
extern "C" hipError_t hipMalloc(void**,size_t) { blocked(5); }
extern "C" hipError_t hipHostMalloc(void**,size_t,unsigned) { blocked(6); }
extern "C" hipError_t hipStreamCreate(hipStream_t*) { blocked(7); }
extern "C" hipError_t hipStreamCreateWithFlags(hipStream_t*,unsigned) { blocked(8); }
extern "C" hsa_status_t hsa_init() { blocked(9); }

static int literal(const char* s) {
  if(!std::strcmp(s,"poll failed (mscclpp failure: InternalError)"))return 1;
  if(!std::strcmp(s,"connect failed (mscclpp failure: SystemError)"))return 2;
  if(!std::strcmp(s,"TcpBootstrap connection timeout (mscclpp failure: Timeout)"))return 3;
  if(!std::strcmp(s,"PAYLOAD_MISMATCH"))return 4;
  return 0;
}
template<class F> static void step(int instance,int phase,F call) {
  instance_id=instance;phase_id=phase;peer_id=-1;emit(0);
  try {call();peer_id=-1;emit(1);}
  catch(const mscclpp::SysError& e) {
    emit(2,2,e.getErrorCode(),literal(e.what()));
    std::fprintf(stderr,"CPU_BOOTSTRAP_ERROR %s\n",e.what());throw;
  } catch(const mscclpp::BaseError& e) {
    emit(2,1,e.getErrorCode(),literal(e.what()));
    std::fprintf(stderr,"CPU_BOOTSTRAP_ERROR %s\n",e.what());throw;
  } catch(const std::exception& e) {
    emit(2,4,0,literal(e.what()));
    std::fprintf(stderr,"CPU_BOOTSTRAP_ERROR %s\n",e.what());throw;
  }
}

int main(int argc,char** argv) {
  if(argc!=4)return 1;
  try {
    int rank=std::stoi(argv[1]);if(rank<0 || rank>=4)return 1;rank_id=rank;
    std::vector<std::unique_ptr<mscclpp::TcpBootstrap>> instances;
    // Retain the first instance while creating the second, matching the native
    // paired bench's baseline/candidate initialization and shared library state.
    for(int i=0;i<2;++i)step(i,1,[&]{
      instances.emplace_back(std::make_unique<mscclpp::TcpBootstrap>(rank,4));
      instances.back()->initialize(std::string(argv[i+2]),120);
    });
    for(int i=0;i<2;++i) {
      auto& b=*instances[i];
      step(i,2,[&]{
        std::array<int,4> data{};data[rank]=16*(i+1)+rank;
        b.allGather(data.data(),sizeof(int));
        for(int peer=0;peer<4;++peer)if(data[peer]!=16*(i+1)+peer)
          throw std::runtime_error("PAYLOAD_MISMATCH");
      });
      step(i,3,[&]{b.barrier();});
      step(i,4,[&]{
        for(int src=0;src<4;++src)for(int dst=0;dst<4;++dst)if(src!=dst) {
          const int tag=100+4*src+dst,want=256*(i+1)+4*src+dst;
          int word=want;
          if(rank==src){peer_id=dst;b.send(&word,sizeof(word),dst,tag);emit(3);}
          if(rank==dst){peer_id=src;b.recv(&word,sizeof(word),src,tag);
            if(word!=want)throw std::runtime_error("PAYLOAD_MISMATCH");emit(4);}
        }
      });
      step(i,6,[&]{b.barrier();});
    }
    step(-1,7,[&]{instances.clear();});
    instance_id=-1;phase_id=8;peer_id=-1;emit(1);
    return 0;
  }catch(const std::exception&){return 2;}
}
