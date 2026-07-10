import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

class F1Score(tf.keras.metrics.Metric):
    def __init__(self, name='f1_score', **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.precision_metric = tf.keras.metrics.Precision()
        self.recall_metric = tf.keras.metrics.Recall()
    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision_metric.update_state(y_true, y_pred, sample_weight)
        self.recall_metric.update_state(y_true, y_pred, sample_weight)
    def result(self):
        p = self.precision_metric.result()
        r = self.recall_metric.result()
        return 2 * ((p * r) / (p + r + tf.keras.backend.epsilon()))
    def reset_states(self):
        self.precision_metric.reset_states()
        self.recall_metric.reset_states()

# -----------------------------
# PARAMETERS
# -----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
PHASE1_EPOCHS = 10
PHASE2_EPOCHS = 30
LR_PHASE1 = 1e-4
LR_PHASE2 = 1e-5

# -----------------------------
# DATA GENERATORS (BINARY MODE)
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    "dataset_new/train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

val_generator = val_datagen.flow_from_directory(
    "dataset_new/val",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_generator = test_datagen.flow_from_directory(
    "dataset_new/test",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# -----------------------------
# CLASS WEIGHTS
# -----------------------------
weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)

class_weights = {
    0: float(weights[0]),
    1: float(weights[1] * 1.3)   # Boost pneumonia class
}

# -----------------------------
# BUILD MODEL ARCHITECTURE
# -----------------------------
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Initially freeze the entire pre-trained base
for layer in base_model.layers:
    layer.trainable = False

# Custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# -----------------------------
# CALLBACKS
# -----------------------------
# These will be active through both phases
early_stop = EarlyStopping(
    patience=7,
    restore_best_weights=True,
    monitor="val_loss"
)

checkpoint = ModelCheckpoint(
    "best_model.h5",
    monitor="val_recall",  # Focus on early detection
    mode="max",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss", 
    patience=3, 
    factor=0.2, 
    verbose=1
)

# -----------------------------
# PHASE 1: TRAIN TOP LAYERS ONLY
# -----------------------------
print("\n--- PHASE 1: Training Top Layers (Frozen Base) ---")
model.compile(
    optimizer=Adam(learning_rate=LR_PHASE1),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall"), F1Score()]
)

history1 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=PHASE1_EPOCHS,
    callbacks=[early_stop, reduce_lr, checkpoint],
    class_weight=class_weights,
    verbose=1
)

# -----------------------------
# PHASE 2: DEEP FINE-TUNING
# -----------------------------
print("\n--- PHASE 2: Unfreezing Deeper Layers ---")

# Unfreeze the last 30 layers
for layer in base_model.layers[-30:]:
    layer.trainable = True

# Recompile with a very low learning rate
model.compile(
    optimizer=Adam(learning_rate=LR_PHASE2),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall"), F1Score()]
)

history2 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=PHASE2_EPOCHS,
    callbacks=[early_stop, reduce_lr, checkpoint],
    class_weight=class_weights,
    verbose=1
)

# -----------------------------
# EVALUATE
# -----------------------------
print("\n--- Final Evaluation ---")
test_loss, test_acc, test_precision, test_recall = model.evaluate(test_generator)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")

# Predictions
preds = model.predict(test_generator)
y_pred = (preds > 0.5).astype("int32").flatten()

cm = confusion_matrix(test_generator.classes, y_pred)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - ResNet50 (Binary)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nClassification Report:")
print(classification_report(test_generator.classes, y_pred))

model.save("resnet50_advanced_pneumonia_model.h5")

# -----------------------------
# PLOT COMBINED GRAPHS
# -----------------------------
plt.figure(figsize=(12,5))

# Combine histories
acc = history1.history['accuracy'] + history2.history['accuracy']
val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss = history1.history['loss'] + history2.history['loss']
val_loss = history1.history['val_loss'] + history2.history['val_loss']

# Accuracy
plt.subplot(1,2,1)
plt.plot(acc, label='Train')
plt.plot(val_acc, label='Validation')
plt.axvline(x=PHASE1_EPOCHS-1, color='r', linestyle='--', label='Unfreeze Point')
plt.title('Accuracy across Phases')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(loss, label='Train')
plt.plot(val_loss, label='Validation')
plt.axvline(x=PHASE1_EPOCHS-1, color='r', linestyle='--', label='Unfreeze Point')
plt.title('Loss across Phases')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
