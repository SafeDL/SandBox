#include <Arduino.h>
#include <SPI.h>
#include <RF24.h>

// NRF24L01 引脚配置
const int CE_PIN = 7;
const int CSN_PIN = 8;

// 地址配置
const byte TX_address[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// RF24对象
RF24 radio(CE_PIN, CSN_PIN);

// 协议定义
#define PC_TO_ARDUINO_CMD 0x70
#define ARDUINO_TO_PC_RES 0x71
#define HDR_STATUS_REP 0x60
#define NRF_FAIL_FLAG 0xFFFFFFFF

// 状态变量
bool nrfInitialized = false;

void setup() {
  Serial.begin(115200);
  
  // 初始化NRF24L01
  nrfInitialized = radio.begin();
  
  if (nrfInitialized) {
    // 配置NRF参数（与原代码保持一致）
    radio.setPayloadSize(32);
    radio.setChannel(0);
    radio.setCRCLength(RF24_CRC_16);
    radio.setPALevel(RF24_PA_MAX);
    radio.setDataRate(RF24_2MBPS);
    radio.openWritingPipe(TX_address);
    radio.stopListening();
    
    // 启用自动ACK
    radio.setAutoAck(true);
    radio.setRetries(5, 15);  // 延迟5*250us，重试15次
  }
  
  // 发送状态报告
  sendStatusReport(nrfInitialized ? 0x01 : 0x00);
}

void loop() {
  if (Serial.available() > 0) {
    processSerialData();
  }
  delay(1);
}

void sendStatusReport(byte status) {
  byte frame[4];
  frame[0] = HDR_STATUS_REP;  // 头部
  frame[1] = 0x01;            // 载荷长度
  frame[2] = status;          // 状态字节
  frame[3] = calculateXorChecksum(frame, 3); // 校验和
  
  Serial.write(frame, 4);
}

void processSerialData() {
  static byte buffer[256];
  static int bufferIndex = 0;
  
  // 读取数据到缓冲区
  while (Serial.available() > 0 && bufferIndex < sizeof(buffer)) {
    buffer[bufferIndex++] = Serial.read();
  }

  // 可能一次读入多帧：这里循环尽可能处理所有“已完整到达”的帧
  while (true) {
    if (bufferIndex < 2) return;

    // 查找帧头
    int frameStart = -1;
    for (int i = 0; i < bufferIndex; i++) {
      if (buffer[i] == PC_TO_ARDUINO_CMD) {
        frameStart = i;
        break;
      }
    }

    if (frameStart == -1) {
      // 没有找到帧头：丢弃缓存
      bufferIndex = 0;
      return;
    }

    // 移动数据到缓冲区开始
    if (frameStart > 0) {
      memmove(buffer, buffer + frameStart, bufferIndex - frameStart);
      bufferIndex -= frameStart;
      if (bufferIndex < 2) return;
    }

    byte payloadLength = buffer[1];
    int totalFrameLength = 2 + payloadLength + 1; // 头部 + 长度 + 载荷 + 校验和
    if (bufferIndex < totalFrameLength) return;

    // 验证校验和
    byte receivedChecksum = buffer[totalFrameLength - 1];
    byte calculatedChecksum = (buffer[0] ^ buffer[1]) ^ calculateXorChecksum(buffer + 2, payloadLength);
    if (receivedChecksum == calculatedChecksum) {
      handleValidFrame(buffer + 2, payloadLength);
      // 移除已处理的帧
      memmove(buffer, buffer + totalFrameLength, bufferIndex - totalFrameLength);
      bufferIndex -= totalFrameLength;
      continue;
    }

    // 校验失败：丢弃1字节，避免卡死在坏数据上
    memmove(buffer, buffer + 1, bufferIndex - 1);
    bufferIndex -= 1;
  }
}

void handleValidFrame(byte* payload, byte payloadLength) {
  if (payloadLength < 14) return; // 序列号(4) + NRF载荷(10) = 14字节最小
  
  // 提取序列号
  uint32_t sequenceId = *(uint32_t*)payload;
  
  // 提取NRF载荷
  byte* nrfPayload = payload + 4;
  int nrfPayloadLength = payloadLength - 4;
  
  // 发送到NRF并测量延迟
  uint32_t nrfLatencyUs = sendToNrfWithLatency(nrfPayload, nrfPayloadLength);
  
  // 发送响应
  sendLatencyResponse(sequenceId, nrfLatencyUs);
}

uint32_t sendToNrfWithLatency(byte* payload, int length) {
  if (!nrfInitialized) {
    return NRF_FAIL_FLAG;
  }
  
  // 准备32字节的发送缓冲区
  byte txBuffer[32];
  memset(txBuffer, 0, 32);
  
  if (length > 32) length = 32;
  memcpy(txBuffer, payload, length);
  
  // 测量NRF发送延迟
  unsigned long startTime = micros();
  bool success = radio.write(txBuffer, 32);
  unsigned long endTime = micros();
  
  if (success) {
    return endTime - startTime;
  } else {
    return NRF_FAIL_FLAG;
  }
}

void sendLatencyResponse(uint32_t sequenceId, uint32_t nrfLatencyUs) {
  byte payload[8];
  *(uint32_t*)payload = sequenceId;
  *(uint32_t*)(payload + 4) = nrfLatencyUs;
  
  byte frame[11]; // 头部(1) + 长度(1) + 载荷(8) + 校验和(1)
  frame[0] = ARDUINO_TO_PC_RES;
  frame[1] = 8; // 载荷长度
  memcpy(frame + 2, payload, 8);
  frame[10] = (frame[0] ^ frame[1]) ^ calculateXorChecksum(payload, 8);
  
  Serial.write(frame, 11);
}

byte calculateXorChecksum(byte* data, int length) {
  byte checksum = 0;
  for (int i = 0; i < length; i++) {
    checksum ^= data[i];
  }
  return checksum;
}