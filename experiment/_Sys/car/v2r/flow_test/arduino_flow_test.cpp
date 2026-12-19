#include <Arduino.h>
#include <SPI.h>
#include <RF24.h>
#include <math.h>

#define MAX_POINTS 10

// 协议常量
#define TIME_SYNC_HEADER 0x43
#define ACK_HEADER 0x44
#define ACK_RECEIVED 0x10
#define ACK_SENT 0x11
#define SYNC_FAILURE_HEADER 0x45
#define DECODING_STATUS_HEADER 0x46
#define CMD_HEADER 0x42

#define MSG_TYPE_COMMAND 0x01
#define MSG_TYPE_NRF_INIT 0x02
#define MSG_TYPE_FLOW_TEST 0x03

#define TRUMPET_ACTIVE 0x01
#define TRUMPET_INACTIVE 0x00

// 测试模式常量
#define TEST_MODE_NORMAL 0x00
#define TEST_MODE_HIGH_FREQ 0x01
#define TEST_MODE_BURST 0x02
#define TEST_MODE_STRESS 0x03

// 解析器状态
enum ParseState {
  WAIT_HEADER = 0,
  READ_PAYLOAD,
  PROCESS_PACKET
};

// 包结构定义
struct PacketInfo {
  byte header;
  int payload_size;
  bool needs_processing;
};

const PacketInfo PACKET_TYPES[] = {
  {TIME_SYNC_HEADER, 5, true},
  {CMD_HEADER, 15, true},
  {ACK_HEADER, 10, false},
  {SYNC_FAILURE_HEADER, 6, false},
  {DECODING_STATUS_HEADER, 15, false}
};

// 流量测试统计
struct FlowStats {
  unsigned long total_packets_received;
  unsigned long total_packets_processed;
  unsigned long total_checksum_errors;
  unsigned long total_buffer_overflows;
  unsigned long total_nrf_send_success;
  unsigned long total_nrf_send_failures;
  unsigned long max_processing_time_us;
  unsigned long min_processing_time_us;
  unsigned long avg_processing_time_us;
  unsigned long processing_time_sum;
  unsigned long last_stats_time;
  unsigned long packets_per_second;
  byte current_test_mode;
  unsigned long test_start_time;
  unsigned long test_duration_ms;
};

FlowStats flow_stats = {0};

// 解析器状态变量
ParseState parseState = WAIT_HEADER;
byte currentHeader = 0;
byte packetBuffer[32];
int expectedPayloadSize = 0;
int receivedBytes = 0;
unsigned long lastPacketTime = 0;

// 时间戳和状态变量
unsigned long localTime = 0;
bool timeIsSynced = false;
bool trumpetActive = false;
unsigned long lastReceivedTime = 0;
bool timeoutSent = false;
unsigned long lastStateMessageTime = 0;
unsigned long lastStatsReportTime = 0;
const unsigned long STATE_MESSAGE_INTERVAL = 1000; // 状态消息间隔
const unsigned long STATS_REPORT_INTERVAL = 5000; // 统计报告间隔

// 流量控制
unsigned long lastSuccessStateTime = 0;
const unsigned long SUCCESS_STATE_INTERVAL = 2000;
int consecutiveErrors = 0;
const int MAX_CONSECUTIVE_ERRORS = 10; // 增加容错

// 测试模式配置
bool testModeActive = false;
unsigned long testModeStartTime = 0;
unsigned long testModeDuration = 30000; // 默认30秒测试
byte testModeType = TEST_MODE_NORMAL;

class AngleToPInterpolator {
private:
  float angle[MAX_POINTS];
  float p[MAX_POINTS];
  int size;

public:
  AngleToPInterpolator() : size(0) {}

  bool addPoint(float angleVal, float pVal) {
    if (size >= MAX_POINTS) return false;
    int i;
    for (i = size - 1; (i >= 0 && angle[i] > angleVal); i--) {
      angle[i + 1] = angle[i];
      p[i + 1] = p[i];
    }
    angle[i + 1] = angleVal;
    p[i + 1] = pVal;
    size++;
    return true;
  }

  float getP(float angleVal) {
    if (size == 0) return 0;
    if (angleVal <= angle[0]) return p[0];
    if (angleVal >= angle[size - 1]) return p[size - 1];
    int i = 0;
    while (i < size - 1 && angle[i + 1] < angleVal) i++;
    float a0 = angle[i], a1 = angle[i + 1];
    float p0 = p[i], p1 = p[i + 1];
    return p0 + (p1 - p0) * (angleVal - a0) / (a1 - a0);
  }
};

AngleToPInterpolator interp;

const int CE_PIN = 7;
const int CSN_PIN = 8;
const byte RX_address[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
const byte TX_address[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

RF24 radio(CE_PIN, CSN_PIN);
byte tx_buf[32];

// 函数声明
void resetParser();
bool parseIncomingData();
void processCompletePacket();
void processSyncPacket();
void processControlPacket();
void processFlowTestPacket();
bool sendSyncAck(unsigned long pcTimestamp);
void sendSyncFailure(byte reason);
void sendAckMessage(byte ackType, unsigned long pcTimestamp);
void sendStateMessage(byte flag, float val1, float val2);
void sendFlowStatsReport();
void sendDecodingStatus(byte flag, float orig_steering, float orig_speed, byte mapped_steering, byte mapped_speed);
byte calculateChecksumInterval(byte array[], int head, int tail);
int map_speed_sigmoid(float speed, float min_speed = 0.20, float max_speed = 1.3, float min_mapped = 5, float max_mapped = 40);
void set_txbuff(byte mapped_steering, byte mapped_speed);
bool canSendMessage(int messageSize);
int getPacketSize(byte header);
void updateFlowStats();
void initFlowStats();
void startFlowTest(byte mode, unsigned long duration);
void stopFlowTest();

void setup() {
  Serial.begin(115200);
  
  // 初始化解析器
  resetParser();
  
  // 初始化统计
  initFlowStats();
  
  // 初始化无线模块
  if (!radio.begin()) {
    sendStateMessage(0x00, 0.0f, 0.0f); 
    consecutiveErrors = MAX_CONSECUTIVE_ERRORS;
  } else {
    radio.setPayloadSize(32);
    radio.setChannel(0);
    radio.setCRCLength(RF24_CRC_16);
    radio.setPALevel(RF24_PA_MAX);
    radio.setDataRate(RF24_2MBPS);
    radio.openWritingPipe(TX_address);
    radio.stopListening();
    consecutiveErrors = 0;
  }

  trumpetActive = false;

  // 初始化插值表
  interp.addPoint(0, 0);
  interp.addPoint(2, 8);
  interp.addPoint(5, 15);
  interp.addPoint(8, 20);
  interp.addPoint(14, 50);
  interp.addPoint(15, 60);
  interp.addPoint(20, 85);
  interp.addPoint(25, 100);
  interp.addPoint(30, 120);

  lastReceivedTime = millis();
  localTime = millis();
  
  // 发送启动消息
  if (canSendMessage(20)) {
    sendStateMessage(0x10, 1.0f, 0.0f); // 流量测试版本启动标识
  }
}

void loop() {
  localTime = millis();
  
  // 非阻塞解析串口数据
  if (Serial.available() > 0) {
    unsigned long start_time = micros();
    
    if (parseIncomingData()) {
      processCompletePacket();
      resetParser();
      
      // 更新处理时间统计
      unsigned long processing_time = micros() - start_time;
      if (flow_stats.total_packets_processed == 0) {
        flow_stats.max_processing_time_us = processing_time;
        flow_stats.min_processing_time_us = processing_time;
      } else {
        flow_stats.max_processing_time_us = max(flow_stats.max_processing_time_us, processing_time);
        flow_stats.min_processing_time_us = min(flow_stats.min_processing_time_us, processing_time);
      }
      flow_stats.processing_time_sum += processing_time;
      flow_stats.total_packets_processed++;
      
      if (flow_stats.total_packets_processed > 0) {
        flow_stats.avg_processing_time_us = flow_stats.processing_time_sum / flow_stats.total_packets_processed;
      }
    }
  }
  
  // 检查测试模式状态
  if (testModeActive) {
    if (localTime - testModeStartTime >= testModeDuration) {
      stopFlowTest();
    }
  }
  
  // 检查超时（节流发送）
  if (((unsigned long)(localTime - lastReceivedTime) > 10000) && !timeoutSent) {
    if (canSendMessage(11)) {
      sendStateMessage(0x05, 0, 0);
      timeoutSent = true;
    }
  }
  
  // 发送统计报告
  if (localTime - lastStatsReportTime >= STATS_REPORT_INTERVAL) {
    updateFlowStats();
    sendFlowStatsReport();
    lastStatsReportTime = localTime;
  }
  
  // 错误恢复：尝试重新初始化无线模块
  if (consecutiveErrors >= MAX_CONSECUTIVE_ERRORS && 
      (localTime - lastStateMessageTime > 5000)) {
    if (radio.begin()) {
      consecutiveErrors = 0;
      if (canSendMessage(11)) {
        sendStateMessage(0x07, 0, 0); // 恢复消息
      }
    }
    lastStateMessageTime = localTime;
  }
}

void initFlowStats() {
  memset(&flow_stats, 0, sizeof(FlowStats));
  flow_stats.min_processing_time_us = UINT32_MAX;
  flow_stats.last_stats_time = millis();
  flow_stats.test_start_time = millis();
}

void updateFlowStats() {
  unsigned long current_time = millis();
  unsigned long time_elapsed = current_time - flow_stats.last_stats_time;
  
  if (time_elapsed > 0) {
    // 计算每秒数据包数量（过去5秒的平均值）
    flow_stats.packets_per_second = (flow_stats.total_packets_received * 1000) / (current_time - flow_stats.test_start_time);
  }
  
  flow_stats.last_stats_time = current_time;
}

void startFlowTest(byte mode, unsigned long duration) {
  testModeActive = true;
  testModeType = mode;
  testModeStartTime = millis();
  testModeDuration = duration;
  flow_stats.current_test_mode = mode;
  flow_stats.test_start_time = millis();
  
  // 重置统计
  initFlowStats();
  
  if (canSendMessage(11)) {
    sendStateMessage(0x11, (float)mode, (float)(duration / 1000)); // 测试开始
  }
}

void stopFlowTest() {
  testModeActive = false;
  flow_stats.test_duration_ms = millis() - flow_stats.test_start_time;
  
  if (canSendMessage(11)) {
    sendStateMessage(0x12, (float)flow_stats.total_packets_received, (float)flow_stats.total_packets_processed); // 测试结束
  }
  
  // 发送最终统计报告
  sendFlowStatsReport();
}

void resetParser() {
  parseState = WAIT_HEADER;
  currentHeader = 0;
  expectedPayloadSize = 0;
  receivedBytes = 0;
}

bool parseIncomingData() {
  while (Serial.available() > 0) {
    switch (parseState) {
      case WAIT_HEADER: {
        byte header = Serial.read();
        int packetSize = getPacketSize(header);
        
        if (packetSize > 0) {
          currentHeader = header;
          packetBuffer[0] = header;
          expectedPayloadSize = packetSize - 1;
          receivedBytes = 1;
          parseState = READ_PAYLOAD;
          flow_stats.total_packets_received++;
        }
        break;
      }
      
      case READ_PAYLOAD: {
        int available = Serial.available();
        int needed = expectedPayloadSize - (receivedBytes - 1);
        int toRead = min(available, needed);
        
        if (toRead > 0) {
          Serial.readBytes(&packetBuffer[receivedBytes], toRead);
          receivedBytes += toRead;
        }
        
        if (receivedBytes >= expectedPayloadSize + 1) {
          parseState = PROCESS_PACKET;
          return true;
        }
        
        // 超时保护
        if (receivedBytes > 1 && (millis() - lastPacketTime > 100)) {
          flow_stats.total_buffer_overflows++;
          resetParser();
        }
        break;
      }
      
      case PROCESS_PACKET:
        return true;
    }
    
    if (parseState == WAIT_HEADER) {
      lastPacketTime = millis();
    }
  }
  return false;
}

void processCompletePacket() {
  lastReceivedTime = millis();
  timeoutSent = false;
  
  switch (currentHeader) {
    case TIME_SYNC_HEADER:
      processSyncPacket();
      break;
    case CMD_HEADER:
      // 检查是否是流量测试包
      if (receivedBytes >= 2 && packetBuffer[1] == MSG_TYPE_FLOW_TEST) {
        processFlowTestPacket();
      } else {
        processControlPacket();
      }
      break;
    default:
      break;
  }
}

void processFlowTestPacket() {
  // 包格式: Header(1) + Type(1) + TestMode(1) + Duration(4) + Checksum(1) = 8字节
  if (receivedBytes != 8) return;
  
  byte calculated_checksum = 0;
  for(int i = 1; i < 7; i++) {
    calculated_checksum ^= packetBuffer[i];
  }

  if (calculated_checksum != packetBuffer[7]) {
    flow_stats.total_checksum_errors++;
    return;
  }

  byte testMode = packetBuffer[2];
  unsigned long duration = 0;
  duration |= (unsigned long)packetBuffer[3] << 0;
  duration |= (unsigned long)packetBuffer[4] << 8;
  duration |= (unsigned long)packetBuffer[5] << 16;
  duration |= (unsigned long)packetBuffer[6] << 24;
  
  if (testMode == 0xFF) {
    // 停止测试命令
    stopFlowTest();
  } else {
    // 启动测试
    startFlowTest(testMode, duration);
  }
  
  // 发送确认
  if (canSendMessage(11)) {
    sendAckMessage(ACK_RECEIVED, 0);
  }
}

void processSyncPacket() {
  if (receivedBytes != 6) return;
  
  byte calculated_checksum = 0;
  for(int i = 0; i < 5; i++) {
    calculated_checksum ^= packetBuffer[i];
  }

  if (calculated_checksum == packetBuffer[5]) {
    unsigned long pcTimestamp = 0;
    pcTimestamp |= (unsigned long)packetBuffer[1] << 0;
    pcTimestamp |= (unsigned long)packetBuffer[2] << 8;
    pcTimestamp |= (unsigned long)packetBuffer[3] << 16;
    pcTimestamp |= (unsigned long)packetBuffer[4] << 24;
    
    timeIsSynced = true;
    
    if (sendSyncAck(pcTimestamp)) {
      consecutiveErrors = max(0, consecutiveErrors - 1);
    } else {
      consecutiveErrors++;
    }
  } else {
    flow_stats.total_checksum_errors++;
    consecutiveErrors++;
  }
}

void processControlPacket() {
  if (receivedBytes != 16) return;

  byte calculated_checksum = 0;
  for(int i = 1; i < 15; i++) {
    calculated_checksum ^= packetBuffer[i];
  }

  if (calculated_checksum != packetBuffer[15]) {
    flow_stats.total_checksum_errors++;
    if (canSendMessage(11)) {
      sendStateMessage(0x04, 0.0f, 0.0f);
    }
    consecutiveErrors++;
    return;
  }

  byte msgType = packetBuffer[1];
  unsigned long pcTimestamp = 0;
  pcTimestamp |= (unsigned long)packetBuffer[2] << 0;
  pcTimestamp |= (unsigned long)packetBuffer[3] << 8;
  pcTimestamp |= (unsigned long)packetBuffer[4] << 16;
  pcTimestamp |= (unsigned long)packetBuffer[5] << 24;

  if (msgType == MSG_TYPE_NRF_INIT) {
    if (radio.begin()) {
      radio.setPayloadSize(32);
      radio.setChannel(0);
      radio.setCRCLength(RF24_CRC_16);
      radio.setPALevel(RF24_PA_MAX);
      radio.setDataRate(RF24_2MBPS);
      radio.openWritingPipe(TX_address);
      radio.stopListening();
      consecutiveErrors = 0;
      
      if (canSendMessage(11)) {
        sendAckMessage(ACK_RECEIVED, pcTimestamp);
      }
    } else {
      consecutiveErrors++;
      if (canSendMessage(11)) {
        sendStateMessage(0x00, 0.0f, 0.0f);
      }
    }
    return;
  }

  if (msgType != MSG_TYPE_COMMAND) {
    return;
  }

  // 处理控制命令
  float steering_tire_angle = 0.0f;
  float speed = 0.0f;
  memcpy(&steering_tire_angle, &packetBuffer[6], sizeof(float));
  memcpy(&speed, &packetBuffer[10], sizeof(float));
  
  bool new_trumpet_state = (packetBuffer[14] == TRUMPET_ACTIVE);
  trumpetActive = new_trumpet_state;
  
  // 映射控制值
  byte mapped_steering;
  if (steering_tire_angle < 0) {
    mapped_steering = (byte)(120 - interp.getP(-steering_tire_angle));
  } else {
    mapped_steering = (byte)(120 + interp.getP(steering_tire_angle));
  }

  byte mapped_speed;
  if (speed < 0) {
    mapped_speed = (byte)(128 - map_speed_sigmoid(-speed));
  } else {
    mapped_speed = (byte)(128 + map_speed_sigmoid(speed));
  }

  // 发送ACK
  if (canSendMessage(11)) {
    sendAckMessage(ACK_RECEIVED, pcTimestamp);
  }

  // 设置发送缓冲区
  set_txbuff(mapped_steering, mapped_speed);

  // 尝试无线发送
  bool radioOk = false;
  if (consecutiveErrors < MAX_CONSECUTIVE_ERRORS) {
    radioOk = radio.write(&tx_buf, sizeof(tx_buf));
  }

  if (radioOk) {
    consecutiveErrors = max(0, consecutiveErrors - 1);
    flow_stats.total_nrf_send_success++;
    
    if (canSendMessage(11)) {
      sendAckMessage(ACK_SENT, pcTimestamp);
    }
    
    if (canSendMessage(11) && (localTime - lastSuccessStateTime > SUCCESS_STATE_INTERVAL)) {
      sendStateMessage(0x02, (float)mapped_steering, (float)mapped_speed);
      lastSuccessStateTime = localTime;
    }
  } else {
    consecutiveErrors++;
    flow_stats.total_nrf_send_failures++;
    if (canSendMessage(11)) {
      sendStateMessage(0x03, steering_tire_angle, speed);
    }
  }
}

void sendFlowStatsReport() {
  // 发送详细统计报告 (分为两个包发送)
  if (!canSendMessage(20)) return;
  
  // 第一个统计包
  byte stats1[20];
  stats1[0] = 0x50; // 统计报告头部
  stats1[1] = 0x01; // 第一部分
  
  memcpy(&stats1[2], &flow_stats.total_packets_received, 4);
  memcpy(&stats1[6], &flow_stats.total_packets_processed, 4);
  memcpy(&stats1[10], &flow_stats.total_checksum_errors, 4);
  memcpy(&stats1[14], &flow_stats.packets_per_second, 4);
  
  byte checksum1 = 0;
  for (int i = 0; i < 18; i++) {
    checksum1 ^= stats1[i];
  }
  stats1[18] = checksum1;
  stats1[19] = 0xAA;
  
  Serial.write(stats1, 20);
  
  delay(10); // 短暂延迟
  
  // 第二个统计包
  if (!canSendMessage(20)) return;
  
  byte stats2[20];
  stats2[0] = 0x50; // 统计报告头部
  stats2[1] = 0x02; // 第二部分
  
  memcpy(&stats2[2], &flow_stats.total_nrf_send_success, 4);
  memcpy(&stats2[6], &flow_stats.total_nrf_send_failures, 4);
  memcpy(&stats2[10], &flow_stats.max_processing_time_us, 4);
  memcpy(&stats2[14], &flow_stats.avg_processing_time_us, 4);
  
  byte checksum2 = 0;
  for (int i = 0; i < 18; i++) {
    checksum2 ^= stats2[i];
  }
  stats2[18] = checksum2;
  stats2[19] = 0xAA;
  
  Serial.write(stats2, 20);
}

// 其余函数实现与原版相同...
bool sendSyncAck(unsigned long pcTimestamp) {
  if (!canSendMessage(11)) return false;
  
  byte response[10]; 
  response[0] = TIME_SYNC_HEADER;
  response[1] = 0x01;
  
  response[2] = (byte)(pcTimestamp & 0xFF);
  response[3] = (byte)((pcTimestamp >> 8) & 0xFF);
  response[4] = (byte)((pcTimestamp >> 16) & 0xFF);
  response[5] = (byte)((pcTimestamp >> 24) & 0xFF);
  
  unsigned long currentLocalTime = millis();
  response[6] = (byte)(currentLocalTime & 0xFF);
  response[7] = (byte)((currentLocalTime >> 8) & 0xFF);
  response[8] = (byte)((currentLocalTime >> 16) & 0xFF);
  response[9] = (byte)((currentLocalTime >> 24) & 0xFF);
  
  byte checksum = 0;
  for (int i = 0; i < 10; i++) {
    checksum ^= response[i];
  }
  
  Serial.write(response, 10);
  Serial.write(checksum);
  return true;
}

void sendSyncFailure(byte reason) {
  if (!canSendMessage(7)) return;
  
  byte response[6];
  response[0] = SYNC_FAILURE_HEADER;
  response[1] = reason;

  unsigned long current_time = millis();
  response[2] = (byte)(current_time & 0xFF);
  response[3] = (byte)((current_time >> 8) & 0xFF);
  response[4] = (byte)((current_time >> 16) & 0xFF);
  response[5] = (byte)((current_time >> 24) & 0xFF);
  
  byte checksum = 0;
  for (int i = 0; i < 6; i++) {
    checksum ^= response[i];
  }
  
  Serial.write(response, 6);
  Serial.write(checksum);
}

void sendAckMessage(byte ackType, unsigned long pcTimestamp) {
  if (!canSendMessage(11)) return;
  
  byte ackData[11];
  ackData[0] = ACK_HEADER;
  ackData[1] = ackType;
  
  ackData[2] = (byte)(pcTimestamp & 0xFF);
  ackData[3] = (byte)((pcTimestamp >> 8) & 0xFF);
  ackData[4] = (byte)((pcTimestamp >> 16) & 0xFF);
  ackData[5] = (byte)((pcTimestamp >> 24) & 0xFF);
  
  unsigned long arduinoTime = millis();
  ackData[6] = (byte)(arduinoTime & 0xFF);
  ackData[7] = (byte)((arduinoTime >> 8) & 0xFF);
  ackData[8] = (byte)((arduinoTime >> 16) & 0xFF);
  ackData[9] = (byte)((arduinoTime >> 24) & 0xFF);
  
  byte checksum = 0;
  for (int i = 0; i < 10; i++) {
    checksum ^= ackData[i];
  }
  ackData[10] = checksum;
  
  Serial.write(ackData, 11);
}

void sendStateMessage(byte flag, float val1, float val2) {
  if (!canSendMessage(11)) return;
  
  if (localTime - lastStateMessageTime < STATE_MESSAGE_INTERVAL && flag != 0x10 && flag != 0x11 && flag != 0x12) {
    return;
  }
  lastStateMessageTime = localTime;
  
  byte data[11];
  data[0] = 0x42;
  data[1] = flag;
  
  memcpy(&data[2], &val1, sizeof(float));
  memcpy(&data[6], &val2, sizeof(float));
  
  data[10] = calculateChecksumInterval(data, 1, 9);
  
  Serial.write(data, 11);
}

void sendDecodingStatus(byte flag, float orig_steering, float orig_speed, byte mapped_steering, byte mapped_speed) {
  if (!canSendMessage(16)) return;
  
  byte data[16];
  data[0] = DECODING_STATUS_HEADER; 
  data[1] = flag;
  
  memcpy(&data[2], &orig_steering, sizeof(float));
  memcpy(&data[6], &orig_speed, sizeof(float));
  
  data[10] = mapped_steering;
  data[11] = mapped_speed;
  data[12] = trumpetActive ? TRUMPET_ACTIVE : TRUMPET_INACTIVE;
  data[13] = 0x00;
  
  byte checksum = 0;
  for (int i = 1; i <= 13; i++) {
    checksum ^= data[i];
  }
  data[14] = checksum;
  data[15] = 0xAA;
  
  Serial.write(data, 16);
}

byte calculateChecksumInterval(byte array[], int head, int tail) {
  byte checksum = 0;
  for (int i = head; i <= tail; i++) {
    checksum ^= array[i];
  }
  return checksum;
}

int map_speed_sigmoid(float speed, float min_speed, float max_speed, float min_mapped, float max_mapped) {
  if (speed <= 0.05 && speed >= -0.05) {
    return 0;
  }
  
  float abs_speed = fabs(speed);
  abs_speed = min(abs_speed, max_speed);

  if (abs_speed <= min_speed) return (int)min_mapped;

  float normalized_speed = (abs_speed - min_speed) / (max_speed - min_speed);
  float sigmoid_speed = 1.0 / (1.0 + exp(-10.0 * (normalized_speed - 0.5)));
  float mapped_val = sigmoid_speed * (max_mapped - min_mapped) + min_mapped;
  return (int)mapped_val;
}

void set_txbuff(byte mapped_steering, byte mapped_speed) {
  tx_buf[0] = 0x55;
  tx_buf[1] = 0x7E;
  tx_buf[2] = 0x01; 
  tx_buf[3] = mapped_steering;
  tx_buf[4] = trumpetActive ? TRUMPET_ACTIVE : TRUMPET_INACTIVE;
  tx_buf[5] = mapped_speed;
  tx_buf[6] = 0x00;
  tx_buf[7] = calculateChecksumInterval(tx_buf, 2, 6);
  tx_buf[8] = 0x7E;
  tx_buf[9] = 0x55;
  
  for (int i = 10; i < 32; i++) {
    tx_buf[i] = 0x00;
  }
}

bool canSendMessage(int messageSize) {
  return Serial.availableForWrite() >= messageSize;
}

int getPacketSize(byte header) {
  for (int i = 0; i < sizeof(PACKET_TYPES) / sizeof(PACKET_TYPES[0]); i++) {
    if (PACKET_TYPES[i].header == header) {
      return PACKET_TYPES[i].payload_size + 1;
    }
  }
  return 0;
}