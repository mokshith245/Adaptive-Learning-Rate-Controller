#include "security/secure_store.h"
#include <fstream>
#include <stdexcept>

namespace alrc {

SecureStore::SecureStore(const Bytes& encryptionKey, const Bytes& authSecret)
    : encryptionKey_(encryptionKey), authSecret_(authSecret) {}

void SecureStore::save(const std::string& filepath,
                       const Bytes& data,
                       const std::string& token) {
    if (!AuthToken::validate(token, authSecret_)) {
        throw std::runtime_error("SecureStore::save: invalid or expired token");
    }

    Bytes encrypted = AesCrypto::encrypt(data, encryptionKey_);

    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) throw std::runtime_error("SecureStore::save: cannot open file: " + filepath);
    ofs.write(reinterpret_cast<const char*>(encrypted.data()),
              static_cast<std::streamsize>(encrypted.size()));
}

SecureStore::Bytes SecureStore::load(const std::string& filepath,
                                     const std::string& token) {
    if (!AuthToken::validate(token, authSecret_)) {
        throw std::runtime_error("SecureStore::load: invalid or expired token");
    }

    std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("SecureStore::load: cannot open file: " + filepath);

    auto size = ifs.tellg();
    ifs.seekg(0);
    Bytes encrypted(static_cast<size_t>(size));
    ifs.read(reinterpret_cast<char*>(encrypted.data()), size);

    return AesCrypto::decrypt(encrypted, encryptionKey_);
}

std::string SecureStore::issueToken(const std::string& subject, size_t lifetime_sec) {
    return AuthToken::issue(subject, authSecret_, lifetime_sec);
}

} // namespace alrc
