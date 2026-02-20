from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense
import matplotlib.pyplot as plt
import random
(x_train, y_train), (x_test, y_test) = mnist.load_data()
idx = random.randint(0, len(x_test) - 1)
img = x_test[idx]       
label = y_test[idx]   
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)
model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(28,28,1)),
    Flatten(),
    Dense(10, activation='softmax')
])
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.fit(x_train, y_train, epochs=3, batch_size=32)
model.save("digit_model.keras")
pred = model.predict(img.reshape(1,28,28,1))
print("Predicted:", pred.argmax())
print("Actual:", label)
plt.imshow(img.squeeze(), cmap='gray')
plt.axis('off')
plt.show()
