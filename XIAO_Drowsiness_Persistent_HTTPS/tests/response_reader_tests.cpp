// These assertions execute the real header's parser and deadline logic during
// C++17 constant evaluation. No Arduino hardware or runtime mock result is used.
// Run: clang++ -std=c++17 -fsyntax-only response_reader_tests.cpp
#include "../BoundedHttpResponse.h"

using bounded_http::ReadResult;

constexpr size_t lengthOf(const char *text) {
  size_t length = 0;
  while (text[length]) ++length;
  return length;
}

struct SimulatedStream {
  const char *bytes;
  size_t length;
  size_t offset = 0;
  uint32_t now = 0;
  uint32_t interval = 0;
  uint32_t nextByteAt = 0;
  bool stayConnected = true;
  bool refuseRead = false;

  constexpr int available() {
    return offset < length && (interval == 0 || now >= nextByteAt) ? 1 : 0;
  }
  constexpr int read() {
    if (refuseRead || !available()) return -1;
    const int result = static_cast<unsigned char>(bytes[offset++]);
    nextByteAt = now + interval;
    return result;
  }
  constexpr bool connected() { return stayConnected || offset < length; }
};

struct Clock {
  SimulatedStream &stream;
  constexpr uint32_t operator()() { return stream.now; }
};

struct Idle {
  SimulatedStream &stream;
  constexpr void operator()() { ++stream.now; }
};

template <size_t Capacity>
constexpr ReadResult read(SimulatedStream &stream, bounded_http::Response<Capacity> &response,
                          int size, bool chunked = false, uint32_t timeout = 10) {
  return bounded_http::readResponse(stream, response, size, chunked, timeout, Clock{stream}, Idle{stream});
}

constexpr bool fixedLengthAndNextResponse() {
  SimulatedStream stream{"{}NEXT", 6};
  bounded_http::Response<8> response;
  return read(stream, response, 2) == ReadResult::OK && response.size() == 2 &&
         response.data()[0] == '{' && response.data()[1] == '}' && response.data()[2] == 0 && stream.offset == 2;
}
static_assert(fixedLengthAndNextResponse(), "Fixed-length body must leave the next message untouched");

constexpr bool exactCapacity() {
  SimulatedStream stream{"12345678", 8};
  bounded_http::Response<8> response;
  return read(stream, response, 8) == ReadResult::OK && response.size() == 8 && response.data()[8] == 0;
}
static_assert(exactCapacity(), "Exactly full body retains its terminating NUL");

constexpr bool oversizedFixedLength() {
  SimulatedStream stream{"123456789", 9};
  bounded_http::Response<8> response;
  return read(stream, response, 9) == ReadResult::TOO_LARGE && stream.offset == 0;
}
static_assert(oversizedFixedLength(), "Oversized fixed body must fail before reading");

constexpr bool unframedKeepAlive() {
  SimulatedStream stream{"{}", 2};
  bounded_http::Response<8> response;
  return read(stream, response, -1) == ReadResult::INVALID_FRAMING && stream.offset == 0;
}
static_assert(unframedKeepAlive(), "Unknown keep-alive length must not wait indefinitely");

constexpr bool stalledFixedLength() {
  SimulatedStream stream{"{", 1};
  bounded_http::Response<8> response;
  return read(stream, response, 2, false, 5) == ReadResult::TIMED_OUT && stream.now == 5 && response.size() == 1;
}
static_assert(stalledFixedLength(), "Connected partial response must hit the total deadline");

constexpr bool prematurelyClosedFixedLength() {
  SimulatedStream stream{"{", 1};
  stream.stayConnected = false;
  bounded_http::Response<8> response;
  return read(stream, response, 2) == ReadResult::INCOMPLETE && stream.now == 0;
}
static_assert(prematurelyClosedFixedLength(), "Disconnected partial response fails immediately");

constexpr bool failedReadMakesNoProgress() {
  SimulatedStream stream{"{}", 2};
  stream.refuseRead = true;
  bounded_http::Response<8> response;
  return read(stream, response, 2, false, 5) == ReadResult::TIMED_OUT && stream.now == 5;
}
static_assert(failedReadMakesNoProgress(), "available > 0 with failed reads cannot spin forever");

constexpr bool trickledBytesDoNotResetDeadline() {
  SimulatedStream stream{"abcd", 4};
  stream.interval = 2;
  bounded_http::Response<8> response;
  return read(stream, response, 4, false, 4) == ReadResult::TIMED_OUT && stream.now == 4 && response.size() == 2;
}
static_assert(trickledBytesDoNotResetDeadline(), "New bytes must not extend the overall deadline");

constexpr bool millisWrapIsSafe() {
  SimulatedStream stream{"", 0};
  stream.now = 0xfffffffdU;
  bounded_http::Response<8> response;
  return read(stream, response, 1, false, 5) == ReadResult::TIMED_OUT && stream.now == 2;
}
static_assert(millisWrapIsSafe(), "Unsigned subtraction keeps timeouts valid across millis rollover");

constexpr bool chunkedAndNextResponse() {
  constexpr const char *wire = "1\r\n{\r\n1\r\n}\r\n0\r\n\r\nNEXT";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) == ReadResult::OK && response.size() == 2 &&
         response.data()[0] == '{' && response.data()[1] == '}' && stream.offset == lengthOf(wire) - 4;
}
static_assert(chunkedAndNextResponse(), "Chunk terminator must be consumed without reading the next message");

constexpr bool chunkExtensionsAndTrailers() {
  constexpr const char *wire = "2 \t;extension=yes\r\n{}\r\n0\r\nX-Test:\tvalue\r\n\r\n";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) == ReadResult::OK && response.size() == 2 && stream.offset == lengthOf(wire);
}
static_assert(chunkExtensionsAndTrailers(), "Bounded extensions and legal tabbed trailers are consumed");

constexpr bool truncatedChunk() {
  constexpr const char *wire = "2\r\n{";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true, 5) == ReadResult::TIMED_OUT && stream.now == 5;
}
static_assert(truncatedChunk(), "A truncated connected chunk must time out");

constexpr bool invalidChunkTerminator() {
  constexpr const char *wire = "1\r\nx\n0\r\n\r\n";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) == ReadResult::INVALID_FRAMING;
}
static_assert(invalidChunkTerminator(), "Chunks require a complete CRLF terminator");

constexpr bool invalidHexSize() {
  constexpr const char *wire = "g\r\n";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) == ReadResult::INVALID_FRAMING;
}
static_assert(invalidHexSize(), "Non-hexadecimal chunk sizes are invalid");

constexpr bool hugeChunkCannotOverflow() {
  constexpr const char *wire = "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF\r\n";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) != ReadResult::OK && response.size() == 0;
}
static_assert(hugeChunkCannotOverflow(), "Hexadecimal size arithmetic must be bounded before multiplication");

constexpr bool bodySumCannotOverflow() {
  constexpr const char *wire = "4\r\nabcd\r\n5\r\nefghi\r\n0\r\n\r\n";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) != ReadResult::OK && response.size() == 4;
}
static_assert(bodySumCannotOverflow(), "Each chunk must fit the remaining body buffer");

constexpr bool stalledTrailer() {
  constexpr const char *wire = "2\r\n{}\r\n0\r\nX-Trailer: unfinished";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true, 5) == ReadResult::TIMED_OUT && stream.now == 5;
}
static_assert(stalledTrailer(), "Optional trailers share the same total deadline");

constexpr bool invalidTrailer() {
  constexpr const char *wire = "2\r\n{}\r\n0\r\ninvalid\r\n\r\n";
  SimulatedStream stream{wire, lengthOf(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) == ReadResult::INVALID_FRAMING;
}
static_assert(invalidTrailer(), "Malformed trailer lines cannot be silently accepted");

constexpr bool overlyLongChunkHeader() {
  char wire[140] = {};
  for (size_t i = 0; i < 138; ++i) wire[i] = '0';
  wire[138] = '\r';
  wire[139] = '\n';
  SimulatedStream stream{wire, sizeof(wire)};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) == ReadResult::INVALID_FRAMING && stream.offset <= 129;
}
static_assert(overlyLongChunkHeader(), "Chunk line parsing must stop at its fixed capacity");

constexpr bool tooManyChunks() {
  char wire[1541] = {};
  const char *chunk = "1\r\nx\r\n";
  for (size_t i = 0; i < 256; ++i) {
    for (size_t j = 0; j < 6; ++j) wire[i * 6 + j] = chunk[j];
  }
  const char *end = "0\r\n\r\n";
  for (size_t j = 0; j < 5; ++j) wire[1536 + j] = end[j];
  SimulatedStream stream{wire, sizeof(wire)};
  bounded_http::Response<512> response;
  return read(stream, response, -1, true) == ReadResult::TOO_LARGE && response.size() == 256;
}
static_assert(tooManyChunks(), "Chunk count is bounded even if decoded bytes fit");

constexpr bool framingBytesAreBounded() {
  char wire[6000] = {};
  const char *chunk = "1;abcdefghijklmnopq=xyz\r\nx\r\n";
  size_t size = 0;
  for (size_t i = 0; i < 200; ++i) {
    for (size_t j = 0; chunk[j]; ++j) wire[size++] = chunk[j];
  }
  const char *end = "0\r\n\r\n";
  for (size_t i = 0; end[i]; ++i) wire[size++] = end[i];
  SimulatedStream stream{wire, size};
  bounded_http::Response<512> response;
  return read(stream, response, -1, true) == ReadResult::TOO_LARGE && response.size() < 200;
}
static_assert(framingBytesAreBounded(), "Chunk extensions have a cumulative framing limit");

constexpr bool tooManyTrailers() {
  char wire[100] = {};
  const char *start = "1\r\nx\r\n0\r\n";
  size_t size = 0;
  for (size_t i = 0; start[i]; ++i) wire[size++] = start[i];
  for (size_t i = 0; i < 16; ++i) {
    const char *trailer = "X:y\r\n";
    for (size_t j = 0; trailer[j]; ++j) wire[size++] = trailer[j];
  }
  wire[size++] = '\r';
  wire[size++] = '\n';
  SimulatedStream stream{wire, size};
  bounded_http::Response<8> response;
  return read(stream, response, -1, true) == ReadResult::TOO_LARGE;
}
static_assert(tooManyTrailers(), "Trailer count is bounded before connection reuse");

constexpr bool zeroBudget() {
  SimulatedStream stream{"{}", 2};
  bounded_http::Response<8> response;
  return read(stream, response, 2, false, 0) == ReadResult::TIMED_OUT && stream.offset == 0;
}
static_assert(zeroBudget(), "No body is read after the freshness budget expires");
