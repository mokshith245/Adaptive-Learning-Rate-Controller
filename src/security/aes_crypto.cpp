#include "security/aes_crypto.h"
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <stdexcept>
#include <memory>

namespace alrc {

AesCrypto::Bytes AesCrypto::generateKey() {
    Bytes key(KEY_SIZE);
    if (RAND_bytes(key.data(), static_cast<int>(KEY_SIZE)) != 1) {
        throw std::runtime_error("RAND_bytes failed to generate key");
    }
    return key;
}

AesCrypto::Bytes AesCrypto::encrypt(const Bytes& plaintext, const Bytes& key) {
    if (key.size() != KEY_SIZE) {
        throw std::runtime_error("Invalid key size for AES-256");
    }

    // Generate random IV
    Bytes iv(IV_SIZE);
    if (RAND_bytes(iv.data(), static_cast<int>(IV_SIZE)) != 1) {
        throw std::runtime_error("RAND_bytes failed to generate IV");
    }

    auto ctx = std::unique_ptr<EVP_CIPHER_CTX, decltype(&EVP_CIPHER_CTX_free)>(
        EVP_CIPHER_CTX_new(), EVP_CIPHER_CTX_free);
    if (!ctx) throw std::runtime_error("EVP_CIPHER_CTX_new failed");

    if (EVP_EncryptInit_ex(ctx.get(), EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1)
        throw std::runtime_error("EVP_EncryptInit_ex failed");

    if (EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_SET_IVLEN, static_cast<int>(IV_SIZE), nullptr) != 1)
        throw std::runtime_error("Failed to set IV length");

    if (EVP_EncryptInit_ex(ctx.get(), nullptr, nullptr, key.data(), iv.data()) != 1)
        throw std::runtime_error("EVP_EncryptInit_ex key/iv failed");

    Bytes ciphertext(plaintext.size());
    int outlen = 0;
    if (EVP_EncryptUpdate(ctx.get(), ciphertext.data(), &outlen,
                          plaintext.data(), static_cast<int>(plaintext.size())) != 1)
        throw std::runtime_error("EVP_EncryptUpdate failed");

    int finalLen = 0;
    if (EVP_EncryptFinal_ex(ctx.get(), ciphertext.data() + outlen, &finalLen) != 1)
        throw std::runtime_error("EVP_EncryptFinal_ex failed");
    outlen += finalLen;
    ciphertext.resize(static_cast<size_t>(outlen));

    Bytes tag(TAG_SIZE);
    if (EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_GET_TAG, static_cast<int>(TAG_SIZE), tag.data()) != 1)
        throw std::runtime_error("Failed to get GCM tag");

    // Pack: [IV | ciphertext | tag]
    Bytes result;
    result.reserve(IV_SIZE + ciphertext.size() + TAG_SIZE);
    result.insert(result.end(), iv.begin(), iv.end());
    result.insert(result.end(), ciphertext.begin(), ciphertext.end());
    result.insert(result.end(), tag.begin(), tag.end());
    return result;
}

AesCrypto::Bytes AesCrypto::decrypt(const Bytes& cipherblob, const Bytes& key) {
    if (key.size() != KEY_SIZE) {
        throw std::runtime_error("Invalid key size for AES-256");
    }
    if (cipherblob.size() < IV_SIZE + TAG_SIZE) {
        throw std::runtime_error("Cipherblob too short");
    }

    // Unpack
    Bytes iv(cipherblob.begin(), cipherblob.begin() + IV_SIZE);
    Bytes tag(cipherblob.end() - TAG_SIZE, cipherblob.end());
    Bytes ciphertext(cipherblob.begin() + IV_SIZE, cipherblob.end() - TAG_SIZE);

    auto ctx = std::unique_ptr<EVP_CIPHER_CTX, decltype(&EVP_CIPHER_CTX_free)>(
        EVP_CIPHER_CTX_new(), EVP_CIPHER_CTX_free);
    if (!ctx) throw std::runtime_error("EVP_CIPHER_CTX_new failed");

    if (EVP_DecryptInit_ex(ctx.get(), EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1)
        throw std::runtime_error("EVP_DecryptInit_ex failed");

    if (EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_SET_IVLEN, static_cast<int>(IV_SIZE), nullptr) != 1)
        throw std::runtime_error("Failed to set IV length");

    if (EVP_DecryptInit_ex(ctx.get(), nullptr, nullptr, key.data(), iv.data()) != 1)
        throw std::runtime_error("EVP_DecryptInit_ex key/iv failed");

    Bytes plaintext(ciphertext.size());
    int outlen = 0;
    if (EVP_DecryptUpdate(ctx.get(), plaintext.data(), &outlen,
                          ciphertext.data(), static_cast<int>(ciphertext.size())) != 1)
        throw std::runtime_error("EVP_DecryptUpdate failed");

    if (EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_SET_TAG, static_cast<int>(TAG_SIZE),
                            const_cast<uint8_t*>(tag.data())) != 1)
        throw std::runtime_error("Failed to set GCM tag");

    int finalLen = 0;
    if (EVP_DecryptFinal_ex(ctx.get(), plaintext.data() + outlen, &finalLen) != 1)
        throw std::runtime_error("Authentication failed: data tampered or wrong key");

    outlen += finalLen;
    plaintext.resize(static_cast<size_t>(outlen));
    return plaintext;
}

AesCrypto::Bytes AesCrypto::encryptString(const std::string& plaintext, const Bytes& key) {
    Bytes pt(plaintext.begin(), plaintext.end());
    return encrypt(pt, key);
}

std::string AesCrypto::decryptString(const Bytes& cipherblob, const Bytes& key) {
    Bytes pt = decrypt(cipherblob, key);
    return std::string(pt.begin(), pt.end());
}

} // namespace alrc
