// Disk-backed parameter store. One file holds ALL weights; tensors are mmap'd
// MAP_SHARED, so the OS page cache is the "RAM-resident subset" and the file is
// the model. Training updates write straight through to the file's pages.
//   prefetch(name) -> pull a tensor into RAM (e.g. next layer, ahead of use)
//   evict(name)    -> flush + drop its pages from RAM
// File layout: [Header][Entry * n_entries][pad to 4096][tensor data, 4096-aligned]
// Later: this is the unit that gets sharded across machines (tensor == shard key).
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace swarm {

struct TensorSpec { std::string name; std::vector<uint32_t> shape; };

class WeightStore {
  static constexpr uint64_t kMagic = 0x314d4c4c594e4954ull;  // file signature "TINYLLM1" (original project name; value kept so existing weight files stay readable)
  static constexpr size_t kPage = 4096, kMaxDims = 4, kNameLen = 64;
  struct Header { uint64_t magic, n_entries, data_start, file_size; };
  struct Entry {
    char name[kNameLen]; uint32_t ndim, shape[kMaxDims]; uint64_t offset, nbytes;  // fp32 for now
  };
  int fd_ = -1; uint8_t* base_ = nullptr; size_t size_ = 0; bool owned_ = false;  // owned_: heap copy (RAM tier) instead of mmap
  std::unordered_map<std::string, const Entry*> idx_;

  static size_t align(size_t x) { return (x + kPage - 1) & ~(kPage - 1); }
  static void check(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

  void map(int flags_prot) {
    struct stat st; check(fstat(fd_, &st) == 0, "fstat");
    size_ = st.st_size;
    void* p = mmap(nullptr, size_, flags_prot, MAP_SHARED, fd_, 0);
    check(p != MAP_FAILED, "mmap");
    base_ = (uint8_t*)p; index();
  }
  void index() {
    auto* h = (Header*)base_;
    check(h->magic == kMagic, "bad magic");
    auto* e = (Entry*)(base_ + sizeof(Header));
    for (uint64_t i = 0; i < h->n_entries; i++) idx_[e[i].name] = &e[i];
  }

 public:
  WeightStore() = default;
  WeightStore(const WeightStore&) = delete;
  ~WeightStore() { close(); }

  struct Layout { Header h; std::vector<Entry> es; };
  static Layout layout(const std::vector<TensorSpec>& specs) {
    size_t table = sizeof(Header) + specs.size() * sizeof(Entry);
    size_t data_start = align(table), off = data_start;
    Layout L; L.es.resize(specs.size());
    for (size_t i = 0; i < specs.size(); i++) {
      auto& s = specs[i]; auto& e = L.es[i];
      check(s.name.size() < kNameLen && s.shape.size() <= kMaxDims, "spec too large");
      std::memset(&e, 0, sizeof e);
      std::strcpy(e.name, s.name.c_str());
      e.ndim = s.shape.size(); uint64_t n = 1;
      for (size_t d = 0; d < s.shape.size(); d++) { e.shape[d] = s.shape[d]; n *= s.shape[d]; }
      e.offset = off; e.nbytes = n * 4; off = align(off + e.nbytes);
    }
    L.h = Header{kMagic, specs.size(), data_start, off};
    return L;
  }

  static void create(const std::string& path, const std::vector<TensorSpec>& specs) {
    Layout L = layout(specs);
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    check(fd >= 0, "open");
    check(ftruncate(fd, L.h.file_size) == 0, "ftruncate");  // sparse: disk allocated on first write
    check(pwrite(fd, &L.h, sizeof L.h, 0) == (ssize_t)sizeof L.h, "write header");
    check(pwrite(fd, L.es.data(), L.es.size() * sizeof(Entry), sizeof L.h) == (ssize_t)(L.es.size() * sizeof(Entry)), "write table");
    ::close(fd);
  }

  // The complete file image in memory (header + table + tensors fetched through get(name)): what a
  // worker stores for a shard and what is shipped between nodes. Same bytes `create` + writes produce.
  static std::string build(const std::vector<TensorSpec>& specs, const std::function<const float*(const std::string&)>& get) {
    Layout L = layout(specs); std::string img(L.h.file_size, '\0');
    memcpy(&img[0], &L.h, sizeof L.h); memcpy(&img[sizeof(Header)], L.es.data(), L.es.size() * sizeof(Entry));
    for (auto& e : L.es) memcpy(&img[e.offset], get(e.name), e.nbytes);
    return img;
  }

  void open(const std::string& path, bool writable = true) {
    fd_ = ::open(path.c_str(), writable ? O_RDWR : O_RDONLY);
    check(fd_ >= 0, "open");
    map(writable ? PROT_READ | PROT_WRITE : PROT_READ);
  }
  // Read the whole file into owned heap memory (the RAM tier). The kernel page cache copy is dropped
  // afterwards, so RAM held = exactly resident_bytes() and the next load really hits the disk.
  void load(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY); check(fd >= 0, "open");
    struct stat st; check(fstat(fd, &st) == 0, "fstat");
    size_ = st.st_size; size_t cap = align(size_);
    void* p = nullptr; check(posix_memalign(&p, kPage, cap) == 0, "alloc");
    for (size_t o = 0; o < size_;) { ssize_t n = pread(fd, (char*)p + o, size_ - o, o); if (n <= 0) { free(p); ::close(fd); throw std::runtime_error("read"); } o += n; }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd);
    base_ = (uint8_t*)p; owned_ = true; index();
  }
  size_t resident_bytes() const { return owned_ ? align(size_) : 0; }
  // The whole file image (header, table, tensors). With load()/adopt() the memory is private and tensors may be modified in place.
  const uint8_t* image() const { return base_; }
  size_t image_size() const { return size_; }
  // Take a file image that is already in memory (e.g. received from another node) instead of reading a file.
  void adopt(const std::string& img) {
    size_ = img.size(); void* p = nullptr; check(posix_memalign(&p, kPage, align(size_)) == 0, "alloc");
    memcpy(p, img.data(), size_); base_ = (uint8_t*)p; owned_ = true; index();
  }
  void close() {
    if (base_ && owned_) { free(base_); base_ = nullptr; owned_ = false; }
    else if (base_) { msync(base_, size_, MS_SYNC); munmap(base_, size_); base_ = nullptr; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    idx_.clear();
  }

  float* data(const std::string& name) { return (float*)(base_ + at(name).offset); }
  size_t numel(const std::string& name) { return at(name).nbytes / 4; }
  void prefetch(const std::string& name) { auto& e = at(name); madvise(base_ + e.offset, e.nbytes, MADV_WILLNEED); }
  void evict(const std::string& name) {
    auto& e = at(name);
    msync(base_ + e.offset, e.nbytes, MS_SYNC);
    madvise(base_ + e.offset, e.nbytes, MADV_DONTNEED);
  }
  void flush() { if (!owned_) msync(base_, size_, MS_ASYNC); }   // a heap-resident store is only written by an explicit save

 private:
  const Entry& at(const std::string& n) {
    auto it = idx_.find(n); check(it != idx_.end(), "unknown tensor"); return *it->second;
  }
};

}  // namespace swarm
