// The secure channel (src/secure.hpp): the primitives against the published test vectors (RFC 7748, RFC 8439) and, with --check FILE, against an independent implementation in Python
// (tests/secure_ref.py gen N > FILE); the Noise XX handshake between two endpoints in memory - who they are, what a tampered or replayed message does - and the encrypted records.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include "../src/secure.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static std::vector<uint8_t> unhexv(const std::string& s) { std::vector<uint8_t> v; if (s == "-") return v; for (size_t i = 0; i + 1 < s.size(); i += 2) v.push_back((uint8_t)std::stoi(s.substr(i, 2), nullptr, 16)); return v; }
static std::string hexs(const uint8_t* p, size_t n) { return crypto::hex(p, n); }
static std::string hexv(const std::vector<uint8_t>& v) { return hexs(v.data(), v.size()); }

int main(int argc, char** argv) {
  // ---- RFC 7748: X25519
  { auto k = unhexv("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"), u = unhexv("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c"); uint8_t o[32]; secure::x25519(o, k.data(), u.data());
    CHECK(hexs(o, 32) == "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"); }
  { auto k = unhexv("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d"), u = unhexv("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493"); uint8_t o[32]; secure::x25519(o, k.data(), u.data());
    CHECK(hexs(o, 32) == "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957"); }
  { auto a = unhexv("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"), b = unhexv("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb"); uint8_t pa[32], pb[32], sa[32], sb[32];
    secure::x25519_base(pa, a.data()); secure::x25519_base(pb, b.data()); CHECK(hexs(pa, 32) == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a" && hexs(pb, 32) == "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f");
    secure::x25519(sa, a.data(), pb); secure::x25519(sb, b.data(), pa); CHECK(hexs(sa, 32) == "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742" && hexs(sb, 32) == hexs(sa, 32)); }
  // ---- RFC 8439: ChaCha20 block (2.3.2), Poly1305 (2.5.2), the AEAD (2.8.2)
  { uint8_t key[32], nonce[12] = {0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0}, blk[64]; for (int i = 0; i < 32; i++) key[i] = (uint8_t)i; secure::chacha20_block(key, 1, nonce, blk);
    CHECK(hexs(blk, 16) == "10f1e7e4d13b5915500fdd1fa32071c4" && hexs(blk + 48, 16) == "b5129cd1de164eb9cbd083e8a2503c4e"); }
  { auto key = unhexv("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b"); const std::string m = "Cryptographic Forum Research Group"; uint8_t tag[16]; secure::poly1305(key.data(), (const uint8_t*)m.data(), m.size(), tag);
    CHECK(hexs(tag, 16) == "a8061dc1305136c6c22b8baf0c0127a9"); }
  { uint8_t key[32]; for (int i = 0; i < 32; i++) key[i] = (uint8_t)(0x80 + i); auto nonce = unhexv("070000004041424344454647"), ad = unhexv("50515253c0c1c2c3c4c5c6c7");
    const std::string pt = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it."; std::vector<uint8_t> ct(pt.size() + 16);
    secure::aead_seal(key, nonce.data(), ad.data(), ad.size(), (const uint8_t*)pt.data(), pt.size(), ct.data());
    CHECK(hexs(ct.data(), 16) == "d31a8d34648e60db7b86afbc53ef7ec2" && hexs(ct.data() + pt.size(), 16) == "1ae10b594f09e26a7e902ecbd0600691");
    std::vector<uint8_t> back(pt.size()); CHECK(secure::aead_open(key, nonce.data(), ad.data(), ad.size(), ct.data(), ct.size(), back.data()) && std::string(back.begin(), back.end()) == pt);
    ct[3] ^= 1; CHECK(!secure::aead_open(key, nonce.data(), ad.data(), ad.size(), ct.data(), ct.size(), back.data()));          // a flipped bit
    ct[3] ^= 1; ad[0] ^= 1; CHECK(!secure::aead_open(key, nonce.data(), ad.data(), ad.size(), ct.data(), ct.size(), back.data()));   // other associated data
    ad[0] ^= 1; ct[pt.size() + 5] ^= 0x80; CHECK(!secure::aead_open(key, nonce.data(), ad.data(), ad.size(), ct.data(), ct.size(), back.data())); }   // a flipped bit of the tag
  // ---- against the independent implementation
  if (argc > 2 && std::string(argv[1]) == "--check") {
    std::ifstream f(argv[2]); std::string line; int n = 0;
    while (std::getline(f, line)) {
      std::istringstream ls(line); std::string kind; ls >> kind; std::vector<std::string> a; std::string w; while (ls >> w) a.push_back(w); n++;
      if (kind == "x25519") { auto k = unhexv(a[0]), u = unhexv(a[1]); uint8_t o[32]; secure::x25519(o, k.data(), u.data()); CHECK(hexs(o, 32) == a[2]); }
      else if (kind == "chacha") { auto k = unhexv(a[0]); auto nc = unhexv(a[2]); uint8_t o[64]; secure::chacha20_block(k.data(), (uint32_t)std::stoul(a[1]), nc.data(), o); CHECK(hexs(o, 64) == a[3]); }
      else if (kind == "poly") { auto k = unhexv(a[0]); auto m = unhexv(a[1]); uint8_t t[16]; secure::poly1305(k.data(), m.data(), m.size(), t); CHECK(hexs(t, 16) == a[2]); }
      else if (kind == "aead") { auto k = unhexv(a[0]), nc = unhexv(a[1]), ad = unhexv(a[2]), pt = unhexv(a[3]); std::vector<uint8_t> ct(pt.size() + 16); secure::aead_seal(k.data(), nc.data(), ad.data(), ad.size(), pt.data(), pt.size(), ct.data()); CHECK(hexv(ct) == a[4]);
        std::vector<uint8_t> back(pt.size() + 1); CHECK(secure::aead_open(k.data(), nc.data(), ad.data(), ad.size(), ct.data(), ct.size(), back.data()) && std::equal(pt.begin(), pt.end(), back.begin())); }
      else if (kind == "hmac") { auto k = unhexv(a[0]), m = unhexv(a[1]); uint8_t o[64]; secure::hmac_sha512(k.data(), k.size(), m.data(), m.size(), o); CHECK(hexs(o, 64) == a[2]); }
      else if (kind == "hkdf") { auto ck = unhexv(a[0]), ikm = unhexv(a[1]); uint8_t o1[64], o2[64]; secure::hkdf2(ck.data(), ikm.data(), ikm.size(), o1, o2); CHECK(hexs(o1, 64) == a[2] && hexs(o2, 64) == a[3]); }
      else if (kind == "noise") {   // both ends with the fixed keys: the three messages, the handshake hash and the transport keys must be those of the independent implementation
        auto is = unhexv(a[0]), ie = unhexv(a[1]), iseed = unhexv(a[2]), rs = unhexv(a[3]), re = unhexv(a[4]), rseed = unhexv(a[5]); uint8_t ipk[32], rpk[32]; crypto::ed25519_pubkey(iseed.data(), ipk); crypto::ed25519_pubkey(rseed.data(), rpk);
        secure::StaticIdentity IA(is.data(), iseed.data(), ipk), RA(rs.data(), rseed.data(), rpk); secure::Handshake I(true, IA, ie.data()), R(false, RA, re.data());
        const std::string m1 = I.write1(); CHECK(hexs((const uint8_t*)m1.data(), m1.size()) == a[6]); CHECK(R.read1(m1));
        const std::string m2 = R.write2(); CHECK(hexs((const uint8_t*)m2.data(), m2.size()) == a[7]); CHECK(I.read2(m2));
        const std::string m3 = I.write3(); CHECK(hexs((const uint8_t*)m3.data(), m3.size()) == a[8]); CHECK(R.read3(m3));
        secure::Transport ti = I.finish(), tr = R.finish(); CHECK(hexs(ti.hash, 64) == a[9] && hexs(tr.hash, 64) == a[9]);
        CHECK(hexs(ti.send_key, 32) + hexs(ti.recv_key, 32) == a[10] && hexs(tr.recv_key, 32) + hexs(tr.send_key, 32) == a[10]);
        CHECK(std::string((const char*)I.peer_pk(), 32) == std::string((const char*)rpk, 32) && std::string((const char*)R.peer_pk(), 32) == std::string((const char*)ipk, 32));
      }
    }
    printf("checked %d lines of the independent implementation: %d checks, %d failed\n", n, checks, fails); return fails ? 1 : 0;
  }
  // ---- a handshake between two nodes, in memory
  std::mt19937_64 g(5); auto rb = [&](uint8_t* p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = (uint8_t)g(); };
  struct Node { uint8_t s[32], seed[32], pk[32]; secure::StaticIdentity id; Node(std::mt19937_64& g) { for (int i = 0; i < 32; i++) { s[i] = (uint8_t)g(); seed[i] = (uint8_t)g(); } crypto::ed25519_pubkey(seed, pk); id = secure::StaticIdentity(s, seed, pk); } };
  Node A(g), B(g), C(g);
  auto run = [&](Node& init, Node& resp, secure::Transport& ti, secure::Transport& tr, int tamper = 0, bool* ok = nullptr) {   // tamper: flip a bit in message 1, 2 or 3
    secure::Handshake I(true, init.id), R(false, resp.id); bool good = true;
    std::string m1 = I.write1(); if (tamper == 1) m1[5] ^= 1; good = good && R.read1(m1);
    std::string m2 = R.write2(); if (tamper == 2) m2[100] ^= 1; good = good && I.read2(m2);
    std::string m3 = good ? I.write3() : std::string(); if (tamper == 3 && !m3.empty()) m3[60] ^= 1; good = good && R.read3(m3);
    if (ok) *ok = good; if (good) { ti = I.finish(); tr = R.finish(); CHECK(memcmp(I.peer_pk(), resp.pk, 32) == 0 && memcmp(R.peer_pk(), init.pk, 32) == 0); }
  };
  secure::Transport ti, tr; bool ok = false; run(A, B, ti, tr, 0, &ok); CHECK(ok);
  CHECK(memcmp(ti.hash, tr.hash, 64) == 0 && memcmp(ti.send_key, tr.recv_key, 32) == 0 && memcmp(ti.recv_key, tr.send_key, 32) == 0 && memcmp(ti.send_key, ti.recv_key, 32) != 0);
  for (int t = 1; t <= 3; t++) { secure::Transport a, b; bool o2 = true; run(A, B, a, b, t, &o2); CHECK(!o2); }   // a bit flipped anywhere in the handshake: it fails, on the side that reads it
  // two handshakes of the same nodes give other keys (fresh ephemeral keys)
  { secure::Transport a, b; run(A, B, a, b); CHECK(memcmp(a.send_key, ti.send_key, 32) != 0 && memcmp(a.hash, ti.hash, 64) != 0); }
  // records: any size, both directions, in order
  for (size_t n : {(size_t)0, (size_t)1, (size_t)15, (size_t)16, (size_t)1000, secure::Transport::kMaxPlain}) {
    std::string pt(n, 0); for (auto& c : pt) c = (char)g(); std::string rec = ti.seal((const uint8_t*)pt.data(), n); CHECK(rec.size() == 2 + n + 16);
    std::string back; CHECK(tr.open((const uint8_t*)rec.data(), (const uint8_t*)rec.data() + 2, rec.size() - 2, back) && back == pt);
    std::string rec2 = tr.seal((const uint8_t*)pt.data(), n); std::string back2; CHECK(ti.open((const uint8_t*)rec2.data(), (const uint8_t*)rec2.data() + 2, rec2.size() - 2, back2) && back2 == pt);
  }
  { std::string r1 = ti.seal((const uint8_t*)"one", 3), r2 = ti.seal((const uint8_t*)"two", 3), out;   // order and replay: a record opens once, in its place
    CHECK(!tr.open((const uint8_t*)r2.data(), (const uint8_t*)r2.data() + 2, r2.size() - 2, out));          // the second before the first
    CHECK(tr.open((const uint8_t*)r1.data(), (const uint8_t*)r1.data() + 2, r1.size() - 2, out) && out == "one");
    CHECK(!tr.open((const uint8_t*)r1.data(), (const uint8_t*)r1.data() + 2, r1.size() - 2, out));          // the first again (a replay)
    CHECK(tr.open((const uint8_t*)r2.data(), (const uint8_t*)r2.data() + 2, r2.size() - 2, out) && out == "two");
    std::string r3 = ti.seal((const uint8_t*)"three", 5); r3[4] ^= 1; CHECK(!tr.open((const uint8_t*)r3.data(), (const uint8_t*)r3.data() + 2, r3.size() - 2, out));   // a flipped bit
    std::string r4 = ti.seal((const uint8_t*)"four", 4); r4[1] ^= 1; CHECK(!tr.open((const uint8_t*)r4.data(), (const uint8_t*)r4.data() + 2, r4.size() - 2, out)); }   // a changed length
  // who is who: a node cannot take another's identity. Three attempts to be B (the responder) towards A:
  //  - C answers with its own static key and certificate but B's public identity key: the certificate is not B's
  { secure::StaticIdentity fake(C.s, C.seed, B.pk); secure::Handshake I(true, A.id), R(false, fake); std::string m1 = I.write1(); CHECK(R.read1(m1)); std::string m2 = R.write2(); CHECK(!I.read2(m2)); }
  //  - C replays B's whole public identity (B's static public key, B's identity key, B's certificate) but does not hold B's static PRIVATE key: the certificate verifies, the Diffie-Hellman cannot match
  { secure::StaticIdentity stolen = B.id; memcpy(stolen.xs, C.s, 32); secure::Handshake I(true, A.id), R(false, stolen); std::string m1 = I.write1(); CHECK(R.read1(m1)); std::string m2 = R.write2(); CHECK(!I.read2(m2)); }
  //  - C uses B's identity key and certificate with a static key of its own: the certificate is for another key
  { secure::StaticIdentity mixed = secure::StaticIdentity(C.s, C.seed, C.pk); memcpy(mixed.pk, B.pk, 32); memcpy(mixed.cert, B.id.cert, 64); secure::Handshake I(true, A.id), R(false, mixed); std::string m1 = I.write1(); CHECK(R.read1(m1)); std::string m2 = R.write2(); CHECK(!I.read2(m2)); }
  // and towards B as the initiator, the same two ways
  { secure::StaticIdentity stolen = A.id; memcpy(stolen.xs, C.s, 32); secure::Handshake I(true, stolen), R(false, B.id); std::string m1 = I.write1(); R.read1(m1); std::string m2 = R.write2(); CHECK(I.read2(m2)); std::string m3 = I.write3(); CHECK(!R.read3(m3)); }
  { secure::StaticIdentity fake(C.s, C.seed, A.pk); secure::Handshake I(true, fake), R(false, B.id); std::string m1 = I.write1(); R.read1(m1); std::string m2 = R.write2(); CHECK(I.read2(m2)); std::string m3 = I.write3(); CHECK(!R.read3(m3)); }
  // a certificate verified once is remembered (the same bytes again need no signature check), and a forged one never becomes valid
  { secure::StaticIdentity fake(C.s, C.seed, B.pk); CHECK(!secure::cert_ok(fake.pk, fake.xpub, fake.cert)); CHECK(!secure::cert_ok(fake.pk, fake.xpub, fake.cert)); CHECK(secure::cert_ok(B.id.pk, B.id.xpub, B.id.cert)); CHECK(secure::cert_ok(B.id.pk, B.id.xpub, B.id.cert)); }
  // ---- the fast X25519 is the same function as the compact one: random inputs, and the edges (zero, one, near p, the top bit, points of small order, scalars of ones and zeros)
  { std::mt19937_64 gg(99); auto r32 = [&](uint8_t* p) { for (int i = 0; i < 32; i++) p[i] = (uint8_t)gg(); };
    int bad = 0, tested = 0; uint8_t k[32], u[32], o1[32], o2[32];
    for (int i = 0; i < 1500; i++) { r32(k); r32(u); secure::x25519(o1, k, u); secure::x25519_ref(o2, k, u); tested++; if (memcmp(o1, o2, 32) != 0) bad++; }
    std::vector<std::string> edge = {"0000000000000000000000000000000000000000000000000000000000000000", "0100000000000000000000000000000000000000000000000000000000000000", "0900000000000000000000000000000000000000000000000000000000000000",
      "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f", "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f", "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
      "f6ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f", "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f", "0900000000000000000000000000000000000000000000000000000000000080", "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
      "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800", "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157"};
    std::vector<std::string> sc = {std::string(64, '0'), std::string(64, 'f'), "01" + std::string(62, '0'), std::string(62, '0') + "80", std::string(62, '0') + "40"};
    for (auto& e : edge) for (int j = 0; j < 8; j++) { auto uu = unhexv(e); if (j < (int)sc.size()) { auto kk = unhexv(sc[j]); secure::x25519(o1, kk.data(), uu.data()); secure::x25519_ref(o2, kk.data(), uu.data()); } else { r32(k); secure::x25519(o1, k, uu.data()); secure::x25519_ref(o2, k, uu.data()); } tested++; if (memcmp(o1, o2, 32) != 0) bad++; }
    for (auto& e : sc) for (int j = 0; j < 4; j++) { auto kk = unhexv(e); r32(u); secure::x25519(o1, kk.data(), u); secure::x25519_ref(o2, kk.data(), u); tested++; if (memcmp(o1, o2, 32) != 0) bad++; }
    CHECK(bad == 0); printf("fast X25519 against the compact one: %d inputs, %d differ\n", tested, bad); }
  // ---- what a handshake costs now (both ends, in this process, a new connection's worth)
  { const int N = 200; auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < N; i++) { secure::Transport a, b; run(A, B, a, b); }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N; printf("handshake (both ends): %.3f ms; one X25519: ", ms);
    uint8_t k[32], u[32] = {9}, o[32]; for (int i = 0; i < 32; i++) k[i] = (uint8_t)(i * 7 + 1); t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 200; i++) { secure::x25519(o, k, u); memcpy(u, o, 32); }
    printf("%.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200); }
  (void)rb;
  if (fails) { printf("%d of %d secure-channel checks FAILED\n", fails, checks); return 1; }
  printf("secure channel: %d checks passed (RFC 7748 and 8439 vectors, handshake, tampering, replay, impersonation)\n", checks); puts("all secure tests passed"); return 0;
}
