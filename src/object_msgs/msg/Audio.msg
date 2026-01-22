# Audio message for raw audio data
std_msgs/Header header
uint32 sample_rate
string format          # e.g., "S16LE" for signed 16-bit little-endian
uint8 channels
uint8[] data          # Raw audio data as bytes

