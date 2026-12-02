## Ex 06 Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

## DATE : 02/12/2026

## NAME : JENOVIYA D

## REGISTRATION NO : 212225040151

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:
To develop an image captioning system that automatically generates meaningful textual descriptions for uploaded images using the BLIP (Bootstrapping Language-Image Pre-training) model. The application provides a simple user interface using Gradio, allowing users to upload images and view the generated captions.

### DESIGN STEPS:

### STEP 1: Install and Import Libraries

Install the required libraries such as Transformers, Torch, Pillow, and Gradio.
Import the necessary Python modules.
Load the pre-trained BLIP image-captioning model and processor.

### STEP 2: Develop Image Captioning Function

Define a function to accept an uploaded image.
Convert the image into RGB format.
Process the image using the BLIP processor.
Generate a caption using the BLIP model.
Decode the generated output into readable text.

### STEP 3: Create Gradio Interface

Create a Gradio interface with an image upload component.
Connect the image-captioning function to the interface.
Display the generated caption as text.
Launch the application and test it with different images.

### PROGRAM:

~~~

!pip install transformers torch gradio pillow


import torch
import gradio as gr
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)


def generate_caption(image):

    if image is None:
        return "Please upload an image"

    image = image.convert("RGB")

    inputs = processor(image, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(**inputs)

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption


demo = gr.Interface(
    fn=generate_caption,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=gr.Textbox(label="Generated Caption"),
    title="Image Captioning Using BLIP",
    description="Upload an image to generate its description."
)


demo.launch(share=True)
~~~

### OUTPUT:

<img width="2368" height="1698" alt="img1" src="https://github.com/user-attachments/assets/7f282b2c-7fd4-4014-985e-646879ca7757" />

<img width="2336" height="1664" alt="img2" src="https://github.com/user-attachments/assets/ecc80587-7f66-462b-8e57-7e95b9196605" />



## RESULT:
Thus, the image captioning prototype was successfully developed using the BLIP pre-trained model and Gradio framework. The application accepts user-uploaded images and automatically generates meaningful textual descriptions.
