#include "security/aes_crypto.h"
#include "security/auth_token.h"
#include "security/secure_store.h"
#include <cassert>
#include <iostream>
#include <stdexcept>

using namespace alrc;

static void test_roundtrip() {
    auto key = AesCrypto::generateKey();
    std::string original = "Hello, World! This is a test of AES-256-GCM encryption.";

    auto encrypted = AesCrypto::encryptString(original, key);
    auto decrypted = AesCrypto::decryptString(encrypted, key);

    assert(decrypted == original);
    assert(encrypted.size() > original.size());  // IV + tag overhead

    std::cout << "  PASSED: roundtrip\n";
}

static void test_tamper_detection() {
    auto key = AesCrypto::generateKey();
    std::string original = "Sensitive data that must not be tampered with";

    auto encrypted = AesCrypto::encryptString(original, key);

    // Tamper with ciphertext (flip a bit in the middle)
    size_t mid = encrypted.size() / 2;
    encrypted[mid] ^= 0x01;

    bool caught = false;
    try {
        AesCrypto::decryptString(encrypted, key);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    assert(caught);

    std::cout << "  PASSED: tamper_detection\n";
}

static void test_wrong_key() {
    auto key1 = AesCrypto::generateKey();
    auto key2 = AesCrypto::generateKey();
    std::string original = "Secret message";

    auto encrypted = AesCrypto::encryptString(original, key1);

    bool caught = false;
    try {
        AesCrypto::decryptString(encrypted, key2);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    assert(caught);

    std::cout << "  PASSED: wrong_key_rejection\n";
}

static void test_empty_plaintext() {
    auto key = AesCrypto::generateKey();
    AesCrypto::Bytes empty;

    auto encrypted = AesCrypto::encrypt(empty, key);
    auto decrypted = AesCrypto::decrypt(encrypted, key);

    assert(decrypted.empty());

    std::cout << "  PASSED: empty_plaintext\n";
}

static void test_auth_token() {
    auto secret = AuthToken::generateSecret();
    auto token = AuthToken::issue("test_user", secret, 3600);

    assert(AuthToken::validate(token, secret));

    auto data = AuthToken::parse(token);
    assert(data.subject == "test_user");

    // Wrong secret should fail
    auto wrong_secret = AuthToken::generateSecret();
    assert(!AuthToken::validate(token, wrong_secret));

    std::cout << "  PASSED: auth_token\n";
}

int main() {
    std::cout << "Running AES Crypto Tests:\n";
    test_roundtrip();
    test_tamper_detection();
    test_wrong_key();
    test_empty_plaintext();
    test_auth_token();
    std::cout << "All AES Crypto tests passed!\n";
    return 0;
}
