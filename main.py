import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
import cv2
import kagglehub
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import plot_model
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# --- Constants ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30  # Kept original value, can be adjusted
LAST_CONV_LAYER_NAME = "conv2d_2"

def setup_and_prepare_data(base_path="."):
    """
    Downloads the dataset and organizes it into train/test directories.
    """
    print("--- 1. Downloading and Setting Up Dataset ---")
    # Download to a subdirectory to keep the root clean
    download_dir = os.path.join(base_path, "dataset")
    os.makedirs(download_dir, exist_ok=True)
    
    dataset_path = kagglehub.dataset_download("ciplab/real-and-fake-face-detection", path=download_dir)
    base_dir = os.path.join(dataset_path, 'real_and_fake_face')

    if not os.path.exists(base_dir):
        print(f"Error: Base directory '{base_dir}' not found after download.")
        return None, None

    train_dir = os.path.join(base_dir, 'train')
    test_dir = os.path.join(base_dir, 'test')

    # Check if reorganization is needed
    if not (os.path.exists(os.path.join(train_dir, 'real')) and os.path.exists(os.path.join(test_dir, 'real'))):
        print("Organizing dataset into 'train' and 'test' directories...")
        try:
            # Define source paths
            training_real_src = os.path.join(base_dir, 'training_real')
            training_fake_src = os.path.join(base_dir, 'training_fake')
            testing_real_src = os.path.join(base_dir, 'testing_real')
            testing_fake_src = os.path.join(base_dir, 'testing_fake')

            # Define destination paths
            train_real_dest = os.path.join(train_dir, 'real')
            train_fake_dest = os.path.join(train_dir, 'fake')
            test_real_dest = os.path.join(test_dir, 'real')
            test_fake_dest = os.path.join(test_dir, 'fake')
            
            # Use rename as an atomic move operation
            os.rename(training_real_src, train_real_dest)
            os.rename(training_fake_src, train_fake_dest)
            os.rename(testing_real_src, test_real_dest)
            os.rename(testing_fake_src, test_fake_dest)
            
            print("Directory reorganization complete.")
        except FileNotFoundError as e:
            print(f"Directory organization error: {e}. The source directories might have been already moved or don't exist.")
            # If the final directories are not there, it's an issue.
            if not (os.path.exists(train_real_dest) and os.path.exists(test_real_dest)):
                 print("Could not find final train/test directories. Aborting.")
                 return None, None
        except Exception as e:
            print(f"An unexpected error occurred during directory reorganization: {e}")
            return None, None
    else:
        print("Train/test directories already structured. Skipping reorganization.")

    return train_dir, test_dir

def create_data_generators(train_dir, test_dir):
    """
    Creates data generators for training, validation, and testing.
    """
    print("\n--- 2. Creating Data Generators ---")
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )

    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='validation'
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    print(f"Class indices: {train_generator.class_indices}")
    return train_generator, val_generator, test_generator

def create_cnn_model():
    """
    Defines and compiles the CNN model architecture.
    """
    print("\n--- 3. Building CNN Model ---")
    inputs = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

    x = Conv2D(32, (3, 3), activation='relu')(inputs)
    x = MaxPooling2D(2, 2)(x)

    x = Conv2D(64, (3, 3), activation='relu')(x)
    x = MaxPooling2D(2, 2)(x)

    # Naming the layer to make it easy to find for Grad-CAM
    x = Conv2D(128, (3, 3), activation='relu', name=LAST_CONV_LAYER_NAME)(x)
    x = MaxPooling2D(2, 2)(x)

    x = Flatten()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    model.summary()
    return model

def train_model(model, train_generator, val_generator):
    """
    Trains the CNN model.
    """
    print("\n--- 4. Training Model ---")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator
    )
    return history

def plot_training_history(history):
    """
    Plots and saves the training and validation accuracy/loss curves.
    """
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_history.png")
    print("\nSaved training history plot to 'training_history.png'")
    plt.show()

def evaluate_model(model, test_generator):
    """
    Evaluates the model on the test set and prints classification results.
    """
    print("\n--- 5. Evaluating Model on Test Set ---")
    test_loss, test_acc = model.evaluate(test_generator)
    print(f"\nTest Accuracy: {test_acc:.2%}")

    y_pred_probs = model.predict(test_generator)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()
    y_true = test_generator.classes

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=test_generator.class_indices.keys(), 
                yticklabels=test_generator.class_indices.keys())
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig("confusion_matrix.png")
    print("Saved confusion matrix to 'confusion_matrix.png'")
    plt.show()

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=test_generator.class_indices.keys()))

def get_img_array_for_gradcam(img_path, size):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=size)
    array = tf.keras.preprocessing.image.img_to_array(img)
    array = np.expand_dims(array, axis=0)
    return array

def make_gradcam_heatmap(img_array_scaled, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array_scaled)
        # For binary classification, the output is a single neuron.
        # We compute the gradient with respect to this single output value.
        class_channel = preds[0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()

def display_gradcam(img_path, heatmap, actual_label, predicted_str, save_filename, alpha=0.5):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image at {img_path}")
        return
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    superimposed_img = cv2.addWeighted(heatmap, alpha, img, 1 - alpha, 0)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title(f"Original (Actual: {actual_label})\n{predicted_str}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(superimposed_img)
    plt.title("Grad-CAM Overlay")
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(save_filename)
    print(f"Saved Grad-CAM plot to '{save_filename}'")
    plt.show()

def run_grad_cam_analysis(model, test_dir, class_indices):
    print("\n--- 6. Running Grad-CAM Analysis ---")
    idx_to_class = {v: k for k, v in class_indices.items()}

    # Define paths for one real and one fake image from the test set
    real_image_path = os.path.join(test_dir, 'real', 'real_00001.jpg')
    fake_image_path = os.path.join(test_dir, 'fake', 'easy_100_1111.jpg')
    
    image_paths_and_labels = {
        "REAL": real_image_path,
        "FAKE": fake_image_path
    }
    
    for actual_label, img_path in image_paths_and_labels.items():
        if not os.path.exists(img_path):
            print(f"Warning: Sample image not found at {img_path}. Skipping Grad-CAM.")
            continue
        
        print(f"\nAnalyzing a {actual_label} image...")
        
        img_array = get_img_array_for_gradcam(img_path, size=IMG_SIZE)
        img_array_scaled = img_array / 255.0
        
        pred_prob = model.predict(img_array_scaled)[0][0]
        pred_index = 1 if pred_prob > 0.5 else 0
        predicted_class_name = idx_to_class[pred_index]
        
        confidence = pred_prob * 100 if pred_index == 1 else (1 - pred_prob) * 100
        predicted_str = f"Prediction: {predicted_class_name.upper()} ({confidence:.2f}%)"

        heatmap = make_gradcam_heatmap(img_array_scaled, model, LAST_CONV_LAYER_NAME)
        if heatmap is not None:
            save_filename = f"gradcam_{actual_label.lower()}.png"
            display_gradcam(img_path, heatmap, actual_label, predicted_str, save_filename)
        else:
            print("Could not generate heatmap.")

if __name__ == "__main__":
    # 1. Setup data directories
    train_dir, test_dir = setup_and_prepare_data(base_path="deepfake-detection-project")

    if train_dir and test_dir:
        # 2. Create data generators
        train_generator, val_generator, test_generator = create_data_generators(train_dir, test_dir)

        # 3. Create and compile model
        model = create_cnn_model()

        # 4. Train model
        history = train_model(model, train_generator, val_generator)
        plot_training_history(history)

        # 5. Evaluate model
        evaluate_model(model, test_generator)
        
        # 6. Run Grad-CAM visualization
        run_grad_cam_analysis(model, test_dir, train_generator.class_indices)
        
        print("\n--- Project Execution Finished ---")
    else:
        print("\nCould not set up dataset. Aborting script.")