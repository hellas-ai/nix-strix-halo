// Only this bench process's threads are moved. Never touches serving threads.
#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

static std::set<int> affinity(pid_t tid) {
  cpu_set_t mask; CPU_ZERO(&mask);
  if (sched_getaffinity(tid, sizeof(mask), &mask)) throw std::runtime_error("AFFINITY_READ");
  std::set<int> result;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) if (CPU_ISSET(cpu, &mask)) result.insert(cpu);
  if (result.empty()) throw std::runtime_error("AFFINITY_EMPTY");
  return result;
}

static void pin(pid_t tid, const std::set<int>& cpus) {
  cpu_set_t mask; CPU_ZERO(&mask);
  if (cpus.empty()) throw std::runtime_error("AFFINITY_EMPTY");
  for (int cpu : cpus) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) throw std::runtime_error("AFFINITY_CPU_RANGE");
    CPU_SET(cpu, &mask);
  }
  if (sched_setaffinity(tid, sizeof(mask), &mask) || affinity(tid) != cpus)
    throw std::runtime_error("AFFINITY_SET");
}

static std::vector<int> own_threads() {
  DIR* directory = opendir("/proc/self/task");
  if (!directory) throw std::runtime_error("OWN_TASK_OPEN");
  std::vector<int> result;
  while (dirent* entry = readdir(directory)) {
    char* end = nullptr; long tid = strtol(entry->d_name, &end, 10);
    if (end && *end == '\0' && tid > 0) result.push_back((int)tid);
  }
  closedir(directory); std::sort(result.begin(), result.end());
  return result;
}

static unsigned long long thread_birth(int tid) {
  std::ifstream stream("/proc/self/task/" + std::to_string(tid) + "/stat");
  std::string text; std::getline(stream, text);
  const auto close = text.rfind(')');
  if (!stream || close == std::string::npos) throw std::runtime_error("OWN_TASK_STAT");
  std::istringstream fields(text.substr(close + 2)); std::string field;
  for (int i = 0; i <= 19; ++i) if (!(fields >> field)) throw std::runtime_error("OWN_TASK_STAT");
  auto result = std::stoull(field);
  if (!result) throw std::runtime_error("OWN_TASK_BIRTH");
  return result;
}

static int topology(int cpu, const char* field) {
  std::ifstream stream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + field);
  int result = -1;
  if (!(stream >> result) || result < 0) throw std::runtime_error("CPU_TOPOLOGY");
  return result;
}

static std::set<int> siblings(int cpu) {
  std::ifstream stream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
  std::string text, part;
  if (!(stream >> text)) throw std::runtime_error("CPU_SIBLINGS");
  std::istringstream list(text); std::set<int> result;
  while (std::getline(list, part, ',')) {
    const auto dash = part.find('-');
    int lo = std::stoi(part.substr(0, dash)), hi = dash == std::string::npos ? lo : std::stoi(part.substr(dash + 1));
    if (lo < 0 || hi < lo || hi >= CPU_SETSIZE) throw std::runtime_error("CPU_SIBLINGS_RANGE");
    for (int value = lo; value <= hi; ++value) result.insert(value);
  }
  if (!result.count(cpu)) throw std::runtime_error("CPU_SIBLINGS_SELF");
  return result;
}

static void print_cpus(const std::set<int>& values) {
  printf("["); bool first = true;
  for (int value : values) { printf("%s%d", first ? "" : ",", value); first = false; }
  printf("]");
}

struct ProxyAffinity {
  int rank, tids[2], cpus[2], packages[2], cores[2], assignment = 0;
  unsigned long long births[2];
  std::set<int> allowed, reserved, nonproxy;
  ProxyAffinity(int r, int baseline, int candidate) : rank(r), tids{baseline, candidate} {
    if (baseline <= 0 || candidate <= 0 || baseline == candidate || baseline == getpid() || candidate == getpid())
      throw std::runtime_error("PROXY_TID_DOMAIN");
    births[0] = thread_birth(baseline); births[1] = thread_birth(candidate);
    allowed = affinity(0);
    std::map<std::pair<int, int>, std::set<int>> physical;
    for (int cpu : allowed) physical[{topology(cpu, "physical_package_id"), topology(cpu, "core_id")}].insert(cpu);
    if (physical.size() < 3) throw std::runtime_error("THREE_PHYSICAL_CORES_REQUIRED");
    // Like model auto placement, choose the highest allowed logical CPU's core.
    // The pair uses two physical cores; model auto has only one proxy instance.
    for (int i = 0; i < 2; ++i) {
      int cpu = -1; std::pair<int,int> chosen;
      for (const auto& row : physical) if (*row.second.rbegin() > cpu) { cpu = *row.second.rbegin(); chosen = row.first; }
      cpus[i] = cpu; packages[i] = chosen.first; cores[i] = chosen.second;
      for (int sibling : siblings(cpu)) {
        if (std::make_pair(topology(sibling, "physical_package_id"), topology(sibling, "core_id")) != chosen)
          throw std::runtime_error("CPU_SIBLINGS_PHYSICAL_ID");
        reserved.insert(sibling);
      }
      physical.erase(chosen);
    }
    std::set_difference(allowed.begin(), allowed.end(), reserved.begin(), reserved.end(),
                        std::inserter(nonproxy, nonproxy.end()));
    // Main moves first, so later workers inherit exclusion of both proxy cores.
    pin((pid_t)syscall(SYS_gettid), nonproxy);
    for (int tid : own_threads()) {
      if (tid == tids[0] || tid == tids[1]) continue;
      const auto original = affinity(tid); std::set<int> reduced;
      std::set_difference(original.begin(), original.end(), reserved.begin(), reserved.end(),
                          std::inserter(reduced, reduced.end()));
      if (reduced.empty()) throw std::runtime_error("NONPROXY_MASK_ONLY_RESERVED");
      if (original != reduced) pin(tid, reduced);
    }
    place(0);
  }
  void place(int which) {
    if (which != 0 && which != 1) throw std::runtime_error("AFFINITY_ASSIGNMENT");
    assignment = which;
    for (int i = 0; i < 2; ++i) {
      if (thread_birth(tids[i]) != births[i]) throw std::runtime_error("PROXY_BIRTH_CHANGED");
      pin(tids[i], {cpus[i ^ which]});
    }
  }
  void attest(const char* point, int sample = -1, int bytes = 0) const {
    int others = 0;
    for (int tid : own_threads()) {
      auto mask = affinity(tid);
      if (tid == tids[0] || tid == tids[1]) continue;
      if (std::any_of(mask.begin(), mask.end(), [&](int c) { return reserved.count(c); }))
        throw std::runtime_error("NONPROXY_USES_RESERVED");
      ++others;
    }
    for (int i = 0; i < 2; ++i)
      if (thread_birth(tids[i]) != births[i] || affinity(tids[i]) != std::set<int>{cpus[i ^ assignment]})
        throw std::runtime_error("PROXY_AFFINITY_CHANGED");
    printf("{\"phase\":\"affinity\",\"rank\":%d,\"pid\":%d,\"point\":\"%s\",\"sample\":%d,\"bytes\":%d,\"assignment\":%d,"
           "\"baseline_tid\":%d,\"candidate_tid\":%d,\"baseline_birth\":%llu,\"candidate_birth\":%llu,"
           "\"baseline_cpu\":%d,\"candidate_cpu\":%d,\"package0\":%d,\"package1\":%d,\"core0\":%d,\"core1\":%d,"
           "\"other_threads_checked\":%d,\"allowed_cpus\":", rank, getpid(), point, sample, bytes, assignment,
           tids[0], tids[1], births[0], births[1], cpus[assignment], cpus[1 ^ assignment],
           packages[0], packages[1], cores[0], cores[1], others);
    print_cpus(allowed); printf(",\"reserved_cpus\":"); print_cpus(reserved);
    printf(",\"main_cpus\":"); print_cpus(affinity(0)); printf("}\n"); fflush(stdout);
  }
};
