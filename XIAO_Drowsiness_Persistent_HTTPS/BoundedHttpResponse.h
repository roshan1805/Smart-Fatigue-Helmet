#pragma once

#include <stddef.h>
#include <stdint.h>

// Independent of Arduino so the framing/deadline code can be host-tested.
namespace bounded_http {

enum class ReadResult { OK, TIMED_OUT, INCOMPLETE, TOO_LARGE, INVALID_FRAMING };

template <size_t Capacity>
class Response {
 public:
  constexpr bool append(int byte) {
    if (used_ == Capacity) return false;
    buffer_[used_++] = static_cast<char>(byte);
    buffer_[used_] = '\0';
    return true;
  }
  constexpr const char *data() const { return buffer_; }
  constexpr size_t size() const { return used_; }
  constexpr size_t remaining() const { return Capacity - used_; }

 private:
  char buffer_[Capacity + 1] = {};
  size_t used_ = 0;
};

template <typename Stream, typename Clock, typename Idle>
class DeadlineInput {
 public:
  constexpr DeadlineInput(Stream &stream, Clock clock, Idle idle, uint32_t timeoutMs)
      : stream_(stream), clock_(clock), idle_(idle), started_(clock()), timeoutMs_(timeoutMs) {}

  constexpr int read() {
    // One deadline for the ENTIRE body, including chunk headers/trailers. A
    // peer sending an occasional byte must not extend the timeout indefinitely.
    while (static_cast<uint32_t>(clock_() - started_) < timeoutMs_) {
      if (stream_.available() > 0) {
        const int value = stream_.read();
        if (value >= 0) return value;
      } else if (!stream_.connected()) {
        error_ = ReadResult::INCOMPLETE;
        return -1;
      }
      idle_();
    }
    error_ = ReadResult::TIMED_OUT;
    return -1;
  }

  constexpr ReadResult error() const { return error_; }

 private:
  Stream &stream_;
  Clock clock_;
  Idle idle_;
  uint32_t started_;
  uint32_t timeoutMs_;
  ReadResult error_ = ReadResult::INCOMPLETE;
};

template <typename Input>
constexpr ReadResult readLine(Input &input, char *line, size_t capacity, size_t &framingBytes) {
  size_t length = 0;
  while (true) {
    const int byte = input.read();
    if (byte < 0) return input.error();
    if (++framingBytes > 4096) return ReadResult::TOO_LARGE;
    if (byte == '\r') {
      const int next = input.read();
      if (next < 0) return input.error();
      if (++framingBytes > 4096) return ReadResult::TOO_LARGE;
      if (next != '\n') return ReadResult::INVALID_FRAMING;
      line[length] = '\0';
      return ReadResult::OK;
    }
    if ((byte < 32 && byte != '\t') || byte > 126 || length + 1 >= capacity) {
      return ReadResult::INVALID_FRAMING;
    }
    line[length++] = static_cast<char>(byte);
  }
}

constexpr bool chunkLength(const char *line, size_t remaining, size_t &length) {
  length = 0;
  size_t digits = 0;
  const char *cursor = line;
  for (; *cursor; ++cursor) {
    unsigned int digit = 0;
    if (*cursor >= '0' && *cursor <= '9') digit = *cursor - '0';
    else if (*cursor >= 'a' && *cursor <= 'f') digit = *cursor - 'a' + 10;
    else if (*cursor >= 'A' && *cursor <= 'F') digit = *cursor - 'A' + 10;
    else break;
    // Bound while parsing, before multiplying, so huge hexadecimal lengths
    // cannot overflow size_t or bypass the fixed response capacity.
    if (length > remaining / 16 || (length == remaining / 16 && digit > remaining % 16)) return false;
    length = length * 16 + digit;
    ++digits;
  }
  if (!digits) return false;
  while (*cursor == ' ' || *cursor == '\t') ++cursor;
  return !*cursor || *cursor == ';';  // Bounded extensions are ignored.
}

template <size_t Capacity, typename Stream, typename Clock, typename Idle>
constexpr ReadResult readResponse(Stream &stream, Response<Capacity> &response, int contentLength,
                        bool chunked, uint32_t timeoutMs, Clock clock, Idle idle) {
  DeadlineInput<Stream, Clock, Idle> input(stream, clock, idle, timeoutMs);
  if (!chunked) {
    // A keep-alive response without either framing mechanism cannot be safely
    // reused. FastAPI supplies Content-Length; Cloudflare may use chunked.
    if (contentLength < 0) return ReadResult::INVALID_FRAMING;
    if (static_cast<size_t>(contentLength) > response.remaining()) return ReadResult::TOO_LARGE;
    for (int i = 0; i < contentLength; ++i) {
      const int byte = input.read();
      if (byte < 0) return input.error();
      if (!response.append(byte)) return ReadResult::TOO_LARGE;
    }
    return ReadResult::OK;
  }

  char line[129] = {};
  size_t framingBytes = 0;
  for (unsigned int chunks = 0; chunks < 256; ++chunks) {
    ReadResult result = readLine(input, line, sizeof(line), framingBytes);
    if (result != ReadResult::OK) return result;
    size_t length = 0;
    if (!chunkLength(line, response.remaining(), length)) return ReadResult::INVALID_FRAMING;
    if (length == 0) {
      // Consume the terminating empty line and bounded optional trailers so no
      // chunk metadata remains to corrupt the next response on this socket.
      for (unsigned int trailers = 0; trailers < 16; ++trailers) {
        result = readLine(input, line, sizeof(line), framingBytes);
        if (result != ReadResult::OK) return result;
        if (!line[0]) return ReadResult::OK;
        size_t colon = 0;
        while (line[colon] && line[colon] != ':') ++colon;
        if (!line[colon] || !colon || line[0] == ' ' || line[0] == '\t') return ReadResult::INVALID_FRAMING;
      }
      return ReadResult::TOO_LARGE;
    }
    for (size_t i = 0; i < length; ++i) {
      const int byte = input.read();
      if (byte < 0) return input.error();
      if (!response.append(byte)) return ReadResult::TOO_LARGE;
    }
    const int cr = input.read();
    if (cr < 0) return input.error();
    const int lf = input.read();
    if (lf < 0) return input.error();
    framingBytes += 2;
    if (framingBytes > 4096) return ReadResult::TOO_LARGE;
    if (cr != '\r' || lf != '\n') return ReadResult::INVALID_FRAMING;
  }
  return ReadResult::TOO_LARGE;
}

}  // namespace bounded_http
