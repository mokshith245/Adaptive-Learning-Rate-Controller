#pragma once

#include <vector>
#include <cstdint>
#include <string>

namespace alrc {

class AesCrypto {
public:
    static constexpr size_t KEY_SIZE = 32;  // 256 bits
    static constexpr size_t IV_SIZE  = 12;  // 96 bits for GCM
    static constexpr size_t TAG_SIZE = 16;  // 128 bits

    using Bytes = std::vector<uint8_t>;

    // Generate a random 256-bit key
    static Bytes generateKey();

    // Encrypt plaintext with AES-256-GCM
    // Returns: [IV(12) | ciphertext | tag(16)]
    static Bytes encrypt(const Bytes& plaintext, const Bytes& key);

    // Decrypt ciphertext produced by encrypt()
    // Throws std::runtime_error on authentication failure
    static Bytes decrypt(const Bytes& cipherblob, const Bytes& key);

    // Convenience: encrypt/decrypt strings
    static Bytes encryptString(const std::string& plaintext, const Bytes& key);
    static std::string decryptString(const Bytes& cipherblob, const Bytes& key);
};

} // namespace alrc
