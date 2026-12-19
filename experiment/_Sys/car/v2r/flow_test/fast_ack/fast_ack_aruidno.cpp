/**
 * @file passthrough_latency_tester.ino
 * @author AI Assistant
 * @brief Arduino firmware for latency testing. It receives test commands,
 *        performs an nRF24 transmission, measures the ACK latency, and
 *        reports the result back to the PC.
 * @version 3.0
 * @date 2025-08-19
 *
 * WIRING (Arduino Mega 2560):
 * nRF24L01 <-> Arduino Mega
 * VCC      <-> 3.3V
 * GND      <-> GND
 * CE       <-> Pin 7
 * CSN      <-> Pin 8
 * SCK      <-> Pin 52 (Hardware SPI)
 * MOSI     <-> Pin 51 (Hardware SPI)
 * MISO     <-> Pin 50 (Hardware SPI)
 */

#include <Arduino.h>
#include <SPI.h>
#include <RF24.h>

// ========== nRF24L01 Configuration ==========
const int CE_PIN = 7;
const int CSN_PIN = 8;
RF24 radio(CE_PIN, CSN_PIN);
// IMPORTANT: The other nRF24L01 device must be configured to listen on this address
// and send an ACK packet.
const byte NRF_ADDRESS[6] = "00001"; 

// ========== Communication Protocol Definitions ==========
#define HDR_SYNC       0x43
#define HDR_TEST_CMD   0x50
#define HDR_TEST_RES   0x51
#define HDR_STATUS_REP 0x60

// ========== Global State ==========
bool nrf_initialized = false;
uint32_t cmd_count = 0;
uint32_t bad_frames = 0;

// (sendFrame, nrfInit, now_ms functions remain the same as before)
// ... [The following functions are copied from the previous version for completeness]

inline uint32_t now_ms() { return millis(); }

void sendFrame(uint8_t hdr, const uint8_t* payload, uint8_t plen) {
  uint8_t chk = hdr ^ plen;
  for (uint8_t i = 0; i < plen; i++) chk ^= payload[i];

  int retries = 10;
  while (retries-- > 0) {
    if (Serial.availableForWrite() >= (int)(2 + plen + 1)) {
      Serial.write(&hdr, 1);
      Serial.write(&plen, 1);
      if (plen > 0) Serial.write(payload, plen);
      Serial.write(&chk, 1);
      Serial.flush();
      return;
    }
    delay(1);
  }
}

bool nrfInit() {
  if (!radio.begin()) return false;
  radio.setPayloadSize(32);
  radio.setChannel(76); // Example channel, ensure it matches the other device
  radio.setCRCLength(RF24_CRC_16);
  radio.setPALevel(RF24_PA_MAX);
  radio.setDataRate(RF24_2MBPS);
  radio.openWritingPipe(NRF_ADDRESS);
  radio.stopListening();
  return true;
}

// =================================================================
//               NEW AND UPDATED FUNCTIONS
// =================================================================

/**
 * @brief Processes a Test Command frame.
 * @param payload The payload from the PC, containing the sequence ID.
 * @param len The length of the payload.
 */
void processTestCommand(const uint8_t* payload, uint8_t len) {
  if (len < 4) return; // Command must contain a 4-byte sequence ID

  uint32_t sequence_id;
  memcpy(&sequence_id, payload, 4);
  cmd_count++;

  uint32_t nrf_latency_us = 0;
  
  if (nrf_initialized) {
    uint8_t radio_payload[32] = "PING"; // Dummy payload for nRF
    
    uint32_t start_us = micros();
    bool success = radio.write(&radio_payload, sizeof(radio_payload));
    uint32_t end_us = micros();

    if (success) {
      nrf_latency_us = end_us - start_us;
    } else {
      // Use a special value to indicate failure
      nrf_latency_us = 0xFFFFFFFF; 
    }
  }

  // Build response payload: [sequence_id (4 bytes), nrf_latency_us (4 bytes)]
  uint8_t response_payload[8];
  memcpy(response_payload, &sequence_id, 4);
  memcpy(response_payload + 4, &nrf_latency_us, 4);
  
  sendFrame(HDR_TEST_RES, response_payload, 8);
}


/**
 * @brief Processes one incoming command frame from the serial buffer.
 */
bool processIncomingFrame() {
  if (Serial.available() < 3) return false;

  uint8_t hdr = Serial.peek();
  if (hdr != HDR_SYNC && hdr != HDR_TEST_CMD) {
    Serial.read(); // Discard unknown byte
    bad_frames++;
    return true;
  }

  Serial.read(); // Consume header
  uint8_t len = Serial.read();
  uint8_t buf[64];
  int need_to_read = len + 1;

  unsigned long timeout = millis() + 50;
  int bytes_read = 0;
  while (bytes_read < need_to_read && millis() < timeout) {
    if (Serial.available() > 0) {
      buf[bytes_read++] = Serial.read();
    }
  }

  if (bytes_read != need_to_read) return false;

  uint8_t chk_calc = hdr ^ len;
  for (int i = 0; i < len; i++) chk_calc ^= buf[i];
  if (chk_calc != buf[len]) {
    bad_frames++;
    return true;
  }

  const uint8_t* payload = buf;

  if (hdr == HDR_SYNC) {
    if (len >= 4) {
      uint32_t pc_ms;
      memcpy(&pc_ms, payload, 4);
      uint8_t response_payload[9];
      response_payload[0] = 0x01;
      memcpy(response_payload + 1, &pc_ms, 4);
      uint32_t ar_ms = now_ms();
      memcpy(response_payload + 5, &ar_ms, 4);
      sendFrame(HDR_SYNC, response_payload, 9);
    }
  } else if (hdr == HDR_TEST_CMD) {
    processTestCommand(payload, len);
  }
  
  return true;
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);

  nrf_initialized = nrfInit();

  uint8_t status_payload[1];
  status_payload[0] = nrf_initialized ? 0x01 : 0x00;
  sendFrame(HDR_STATUS_REP, status_payload, 1);
}

void loop() {
  while (processIncomingFrame()) {
    // Keep processing
  }
}