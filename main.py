import numpy as np
import matplotlib.pyplot as plt 
import streamlit as st 
import tensorflow as tf
from PIL import Image

def main():
    st.title('CIFAR-10 Web Classifier')
    st.write("Upload any image that you think fits the classes and see whether the predictions are correct!")

    file = st.file_uploader("Please upload an image", type=['jpg','png'])
    if file:
        image = Image.open(file)
        st.image(image, use_column_width=True)

        # Preprocess image
        resized_image = image.resize((32,32))
        img_array = np.array(resized_image) / 255.0
        img_array = img_array.reshape((1,32,32,3))

        # Load model
        model = tf.keras.models.load_model('cifar10_cnn_model.keras')

        # Predict
        predictions = model.predict(img_array)

        # Correct CIFAR-10 classes (10 classes)
        cifar10_classes = [
            'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 
            'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
        ]

        # Plot horizontal bar chart
        fig, ax = plt.subplots()
        y_pos = np.arange(len(cifar10_classes))  # 0..9, length=10
        ax.barh(y_pos, predictions[0], align='center')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(cifar10_classes)
        ax.invert_yaxis()  # highest probability on top
        ax.set_xlabel("Probability")
        ax.set_title('~ CIFAR-10 Predictions ~')

        st.pyplot(fig)

        # Optional: show top prediction
        top_index = np.argmax(predictions[0])
        st.write(f"**Predicted Class:** {cifar10_classes[top_index]} "
                 f"with probability {predictions[0][top_index]:.2f}")

    else:
        st.text("You Have Not Uploaded An Image Yet.")

if __name__ == '__main__':
    main()