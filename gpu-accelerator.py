import tensorflow as tf
print("Using GPU:", tf.test.is_gpu_available())
print("Logical GPUs:", len(tf.config.list_logical_devices('GPU')))

# quick matmul test to confirm GPU usage
with tf.device('/GPU:0'):
    a = tf.random.normal([1000, 1000])
    b = tf.random.normal([1000, 1000])
    c = tf.matmul(a, b)
print("Matmul complete")
