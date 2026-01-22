# object_msgs/msg/Detection.msg

string color          # e.g. "red", "blue", "green"
float32 size          # radius/size on screen (your choice of units)
float32 certainty     # 0.0 to 1.0 confidence

geometry_msgs/Point position  # use x, y; z can be 0