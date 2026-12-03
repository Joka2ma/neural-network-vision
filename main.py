from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense,Input

from data import generate_image_dataset

# 1. Load Dataset

X,y = generate_image_dataset(samples_per_class=200)

# 2 Split into training and tests sets (80% train and 20% test)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# 3. Build the sequential neural network

model = Sequential([
    Input(shape=(64,)),
    Dense(32,activation="relu"),
    Dense(16,activation="relu"),
    Dense(3,activation="softmax"),
])

# 4 Compile
"""compile the model with adam ,loss='sparse_categorical-crossentropy,metrics=['accuracy]"""
model.compile(
    optimizer = 'adam',
    loss = 'sparse_categorical_crossentropy',
    metrics =['accuracy']
)

# 5 Train the model
model.fit(
    X_train,
    y_train,
    epochs =15,
    validation_data=(X_test,y_test),
)

# 6. Evaluate final accuracy on unseen test data

test_loss,test_acc = model.evaluate(X_test,y_test,verbose=0)
print(f"\nTest Accuracy: {test_acc:.2%}")