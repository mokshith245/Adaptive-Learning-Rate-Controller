#include "common/logger.h"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <sstream>

namespace alrc {

Logger& Logger::instance() {
    static Logger logger;
    return logger;
}

void Logger::setLevel(LogLevel level) {
    std::lock_guard<std::mutex> lock(mutex_);
    level_ = level;
}

void Logger::log(LogLevel level, const std::string& message) {
    if (level < level_) return;

    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;

    const char* levelStr = "???";
    switch (level) {
        case LogLevel::DEBUG: levelStr = "DBG"; break;
        case LogLevel::INFO:  levelStr = "INF"; break;
        case LogLevel::WARN:  levelStr = "WRN"; break;
        case LogLevel::ERROR: levelStr = "ERR"; break;
    }

    std::ostringstream oss;
    oss << std::put_time(std::localtime(&time_t), "%H:%M:%S")
        << "." << std::setfill('0') << std::setw(3) << ms.count()
        << " [" << levelStr << "] " << message << "\n";

    std::lock_guard<std::mutex> lock(mutex_);
    std::cerr << oss.str();
}

} // namespace alrc
