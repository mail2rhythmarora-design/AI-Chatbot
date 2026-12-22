import streamlit as st
import random
import torch

from transformers import pipeline
from diffusers import StableDiffusionPipeline
from gtts import gTTS
from deep_translator import GoogleTranslator


# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="wide"
)


st.title("🤖 Intellibot:AI assistant")
st.write(
    "AI Chatbot with GPT-2, Machine Learning Assistant, Translation, Voice and Image Generation"
)



# =====================================
# LOAD GPT-2 MODEL
# =====================================

@st.cache_resource
def load_gpt_model():

    generator = pipeline(
        "text-generation",
        model="gpt2"
    )

    return generator


generator = load_gpt_model()



# =====================================
# ML RULE BASED CHATBOT
# =====================================


responses = {

    "Greetings":[
        "Hello! How can I help you with Machine Learning?",
        "Hi! Ask me anything about Machine Learning."
    ],


    "Machine Learning":[
        "Machine Learning is a branch of Artificial Intelligence that allows computers to learn from data and make predictions."
    ],


    "Types":[
        "Types of ML are Supervised Learning, Unsupervised Learning, Semi-Supervised Learning and Reinforcement Learning."
    ],


    "Cleaning":[
        "Data cleaning includes handling missing values, removing duplicates and correcting data types."
    ],


    "Algorithms":[
        "Popular algorithms are Logistic Regression, Decision Tree, Random Forest, SVM, Naive Bayes, KNN and Gradient Boosting."
    ],


    "thank":[
        "You're welcome! Feel free to ask more questions."
    ]

}



def ml_chatbot(text):

    text = text.lower()


    if text in ["hi","hello","hey"]:
        return random.choice(responses["Greetings"])


    elif "what is machine learning" in text:
        return responses["Machine Learning"][0]


    elif "types" in text:
        return responses["Types"][0]


    elif "clean" in text:
        return responses["Cleaning"][0]


    elif "algorithm" in text:
        return responses["Algorithms"][0]


    elif "thank" in text:
        return responses["thank"][0]


    else:
        return "I only answer Machine Learning related questions."




# =====================================
# GPT-2 CHATBOT
# =====================================


def ai_chatbot(text):

    result = generator(
        text,
        max_new_tokens=50,
        pad_token_id=50256
    )


    response = result[0]["generated_text"]


    if response.startswith(text):
        response = response[len(text):].strip()


    return response




# =====================================
# TRANSLATION
# =====================================


def translate_text(text):

    result = GoogleTranslator(
        source="auto",
        target="hi"
    ).translate(text)

    return result




# =====================================
# TEXT TO SPEECH
# =====================================


def text_to_speech(text):

    hindi = translate_text(text)


    tts = gTTS(
        text=hindi,
        lang="hi"
    )


    tts.save(
        "speech.mp3"
    )


    return "speech.mp3"




# =====================================
# LOAD STABLE DIFFUSION ONLY WHEN USED
# =====================================


@st.cache_resource
def load_image_model():

    model_id = "runwayml/stable-diffusion-v1-5"


    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32
    )


    pipe.to("cpu")


    return pipe




# =====================================
# SIDEBAR MENU
# =====================================


option = st.sidebar.selectbox(
    "Choose Feature",

    [
        "ML Chatbot",
        "GPT-2 Chatbot",
        "Translate Text",
        "Text To Speech",
        "Image Generation"
    ]
)




# =====================================
# ML CHATBOT
# =====================================

if option == "ML Chatbot":

    st.subheader("🧠 Machine Learning Chatbot")


    user_input = st.text_input(
        "Ask your ML question"
    )


    if st.button("Send"):

        answer = ml_chatbot(user_input)

        st.success(answer)




# =====================================
# GPT CHATBOT
# =====================================


elif option == "GPT-2 Chatbot":

    st.subheader("🤖 GPT-2 AI Chatbot")


    user_input = st.text_input(
        "Enter your message"
    )


    if st.button("Generate"):

        answer = ai_chatbot(user_input)

        st.success(answer)




# =====================================
# TRANSLATION
# =====================================


elif option == "Translate Text":

    st.subheader("🌐 Language Translator")


    text = st.text_input(
        "Enter text"
    )


    if st.button("Translate"):

        result = translate_text(text)

        st.success(result)




# =====================================
# TEXT TO SPEECH
# =====================================


elif option == "Text To Speech":

    st.subheader("🔊 Text To Speech")


    text = st.text_input(
        "Enter text"
    )


    if st.button("Convert"):


        file = text_to_speech(text)


        audio = open(
            file,
            "rb"
        )


        st.audio(
            audio.read(),
            format="audio/mp3"
        )




# =====================================
# IMAGE GENERATION
# =====================================


elif option == "Image Generation":

    st.subheader("🎨 AI Image Generator")


    prompt = st.text_input(
        "Describe your image"
    )


    if st.button("Generate Image"):


        with st.spinner("Loading Stable Diffusion..."):


            pipe = load_image_model()


            image = pipe(
                prompt,
                num_inference_steps=20
            ).images[0]


            st.image(image)





# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.write(
    "Developed using Streamlit + Transformers + Stable Diffusion"
)
