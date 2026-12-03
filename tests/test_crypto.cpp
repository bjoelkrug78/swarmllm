// SHA-512 and Ed25519 against known answers (FIPS 180-4, RFC 8032) and basic properties. tests/crypto_demo.sh also checks them bit for bit against Python.
#include <chrono>
#include <cstdio>
#include "../src/crypto.hpp"
using namespace swarm::crypto;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static std::vector<uint8_t> H(const char* s) { std::vector<uint8_t> v(strlen(s) / 2); unhex(s, v.data(), v.size()); return v; }
int main() {
  CHECK(sha512_hex("abc") == "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
  CHECK(sha512_hex("") == "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e");
  { std::string m(1000, 'a'); uint8_t d[64]; sha512((const uint8_t*)m.data(), m.size(), d); CHECK(hex(d, 64).substr(0, 16) == "67ba5535a46e3f86"); }   // (checked against Python hashlib)
  struct V { const char *seed, *pk, *msg, *sig; } vs[] = {   // RFC 8032, section 7.1, tests 1 and 2
    {"9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"},
    {"4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"}};
  for (auto& v : vs) {
    auto seed = H(v.seed), msg = H(v.msg); uint8_t pk[32], sig[64];
    ed25519_pubkey(seed.data(), pk); CHECK(hex(pk, 32) == v.pk);
    ed25519_sign(seed.data(), pk, msg.data(), msg.size(), sig); CHECK(hex(sig, 64) == v.sig);
    CHECK(ed25519_verify(pk, msg.data(), msg.size(), sig));
    uint8_t bad[64]; memcpy(bad, sig, 64); bad[5] ^= 1; CHECK(!ed25519_verify(pk, msg.data(), msg.size(), bad));      // a changed signature
    bad[5] ^= 1; bad[40] ^= 1; CHECK(!ed25519_verify(pk, msg.data(), msg.size(), bad));                              // a changed S
    std::string other = std::string((const char*)msg.data(), msg.size()) + "x"; CHECK(!ed25519_verify(pk, (const uint8_t*)other.data(), other.size(), sig));   // another message
  }
  { KeyPair a = KeyPair::generate(), b = KeyPair::generate(); const std::string m = "synczero test message"; const std::string s = a.sign_hex(m);
    CHECK(verify_hex(a.pk_hex(), m, s)); CHECK(!verify_hex(b.pk_hex(), m, s)); CHECK(!verify_hex(a.pk_hex(), m + "!", s)); CHECK(!verify_hex("zz", m, s)); CHECK(!verify_hex(a.pk_hex(), m, s.substr(2))); }
  { KeyPair a = KeyPair::generate(); const std::string m = "timing"; auto t0 = std::chrono::steady_clock::now(); std::string s; for (int i = 0; i < 20; i++) s = a.sign_hex(m);
    auto t1 = std::chrono::steady_clock::now(); bool ok = true; for (int i = 0; i < 20; i++) ok &= verify_hex(a.pk_hex(), m, s); auto t2 = std::chrono::steady_clock::now();
    CHECK(ok); printf("  sign %.2f ms, verify %.2f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count() / 20, std::chrono::duration<double, std::milli>(t2 - t1).count() / 20); }
  if (fails) { printf("%d crypto checks FAILED\n", fails); return 1; }
  puts("all crypto tests passed"); return 0;
}
