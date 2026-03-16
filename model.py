import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input  # ← ADD THIS
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

train_dir = "./ddata/train/real"
test_dir  = "./ddata/train/fake"
#dataset_real = "./ddata/train/real"
#dataset_fake = "./ddata/train/fake"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

# ===============================
# Data Generators — NO rescale!
# ===============================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,  # ← REPLACES rescale=1./255
    validation_split=0.2,
    horizontal_flip=True,
    rotation_range=10,
    zoom_range=0.1,
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input   # ← SAME here
)

train_data = train_datagen.flow_from_directory(
    train_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode="binary", subset="training"
)
val_data = train_datagen.flow_from_directory(
    train_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode="binary", subset="validation"
)
test_data = val_test_datagen.flow_from_directory(
    test_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode="binary", shuffle=False
)

# ===============================
# Model
# ===============================
base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(256, 256, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)        # ← helps stabilize training
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# ===============================
# Compile
# ===============================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ===============================
# Callbacks
# ===============================
callbacks = [
    EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss"),
    ReduceLROnPlateau(factor=0.5, patience=2, monitor="val_loss"),
    ModelCheckpoint("best_model.keras", save_best_only=True, monitor="val_accuracy")
]

# ===============================
# Phase 1: Train head only
# ===============================
history = model.fit(
    train_data, validation_data=val_data,
    epochs=EPOCHS, callbacks=callbacks
)

# ===============================
# Phase 2: Fine-tune top layers
# ===============================
base_model.trainable = True
for layer in base_model.layers[:-20]:   # freeze all but last 20 layers
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # ← much lower LR for fine-tuning
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_data, validation_data=val_data,
    epochs=10, callbacks=callbacks
)

# ===============================
# Evaluate + Save
# ===============================
test_loss, test_acc = model.evaluate(test_data)
print("Test Accuracy:", test_acc)
model.save("fake_image_detector_model.keras")  # .keras format is preferred over .h5