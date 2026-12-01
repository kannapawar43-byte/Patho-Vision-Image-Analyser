import base64
from html import escape
from io import BytesIO
import json
import os
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "results" / "examples" / "input"
EXAMPLES = {
    "Colon adenocarcinoma": ("colonca4273.jpeg", "colon_aca"),
    "Benign colon tissue": ("colonn4021.jpeg", "colon_n"),
    "Lung adenocarcinoma": ("lungaca3915.jpeg", "lung_aca"),
    "Benign lung tissue": ("lungn4429.jpeg", "lung_n"),
    "Lung squamous cell carcinoma": ("lungscc4429.jpeg", "lung_scc"),
}
MAX_PIXELS = 24_000_000
MAX_BYTES = 16 * 1024 * 1024


@st.cache_resource(show_spinner=False)
def load_model():
    from scripts.inference import PathoVisionClassifier
    return PathoVisionClassifier()


def check_image(contents):
    if len(contents) > MAX_BYTES:
        raise ValueError("Choose a JPG or PNG no larger than 16 MB.")
    with Image.open(BytesIO(contents)) as original:
        if original.format not in {"JPEG", "PNG"}:
            raise ValueError("Choose a JPG or PNG image.")
        if original.width * original.height > MAX_PIXELS:
            raise ValueError("Choose an image with at most 24 million pixels.")
        preview = original.convert("RGB")
        preview.thumbnail((1000, 1000))
        return preview


def run_inference(contents):
    original = check_image(contents)
    model = load_model()
    prediction, heatmap, overlay, probabilities = model.analyze(BytesIO(contents))
    positive = bool(heatmap.max() > 0)
    return original, overlay, prediction, positive, dict(zip(model.labels, map(float, probabilities)))


def show_images(output):
    original, overlay, _, positive, _ = output
    before, after = st.columns(2)
    with before:
        st.image(original, caption="Original tissue image", width="stretch")
    with after:
        if positive:
            preview = overlay.copy()
            preview.thumbnail((1000, 1000))
            st.image(preview, caption="Grad-CAM heatmap", width="stretch")
            st.html('<div class="pv-scale"><span>Less evidence</span><i aria-hidden="true"></i><span>More</span></div>')
        else:
            st.info("No positive Grad-CAM signal for this prediction. The model still produced a class score.")
    st.html('<div class="pv-guide-link"><a href="#heatmap-guide">How to read this heatmap</a></div>')


def format_score(score, digits=2):
    threshold = 10 ** -digits
    percentage = score * 100
    if 100 - threshold / 2 <= percentage < 100:
        return f">{100 - threshold:.{digits}f}%"
    if 0 < percentage < threshold / 2:
        return f"<{threshold:.{digits}f}%"
    return f"{percentage:.{digits}f}%"


def show_prediction(output, filename, known):
    _, overlay, prediction, positive, probabilities = output
    st.subheader("Prediction", anchor=False)
    st.html(
        '<div class="pv-result">'
        f'<strong>{escape(prediction.label.replace(" - ", " · "))}</strong>'
        f'<span>{escape(format_score(prediction.score))} model score</span>'
        '</div>'
    )
    if known:
        st.caption(f"LC25000 label for this sample · {known}")
        matches = prediction.code == EXAMPLES[known][1]
        status = "Matches the dataset label" if matches else "Differs from the dataset label"
        variant = "pv-correct" if matches else "pv-mismatch"
        st.html(f'<p class="pv-label-status {variant}">{status}</p>')
    with st.expander("All five class scores", expanded=True):
        rows = []
        for name, score in probabilities.items():
            label = escape(name.replace(" - ", " · "))
            rows.append(
                f'<li><span>{label}</span><span>{escape(format_score(score, 1))}</span>'
                f'<meter aria-label="{label}" min="0" max="1" value="{score:.8f}"></meter></li>'
            )
        st.html(f'<ul class="pv-scores">{"".join(rows)}</ul>')
    if positive:
        with BytesIO() as png:
            overlay.save(png, format="PNG")
            st.download_button("Download Grad-CAM PNG", png.getvalue(), file_name=f"{Path(filename).stem}-gradcam.png",
                               mime="image/png", on_click="ignore", width="stretch")


def load_example(label):
    st.session_state.pv_source_type = "Built-in sample"
    st.session_state.pv_sample = label


def show_heatmap_guide():
    st.html("""
        <section class="pv-guide" id="heatmap-guide" aria-labelledby="pv-guide-title">
          <p class="pv-eyebrow">Grad-CAM field guide</p>
          <h2 id="pv-guide-title">Read the heatmap</h2>
          <p>The overlay estimates which parts of the image gave the model positive evidence for its predicted class.</p>
          <div class="pv-guide-ramp" aria-hidden="true"></div>
          <div class="pv-colors">
            <div><span class="pv-swatch pv-low" aria-hidden="true"></span><strong>Cool colors</strong><small>Little positive evidence</small></div>
            <div><span class="pv-swatch pv-mid" aria-hidden="true"></span><strong>Green and yellow</strong><small>Increasing positive evidence</small></div>
            <div><span class="pv-swatch pv-high" aria-hidden="true"></span><strong>Orange and red</strong><small>Strongest evidence in this image</small></div>
          </div>
          <div class="pv-guide-uses">
            <article><h3>Compare with the original</h3><p>Check what lies under the warm areas. A highlight on a blank edge or stain artifact can prompt a closer look at why the model made that prediction.</p></article>
            <article><h3>Review the predicted class</h3><p>The map explains the class the model picked, even when that class is wrong. Colors are scaled within each image. A red area can mark model evidence without identifying a tissue boundary.</p></article>
          </div>
        </section>
    """)
    st.subheader("Compare a correct prediction with a mistake", anchor=False)
    correct, mistake = st.columns(2, gap="medium")
    with correct, st.container(border=True, key="pv_case_correct"):
        st.markdown("**Colon adenocarcinoma**")
        st.caption("Dataset label and model prediction agree. Compare the overlay with the original tissue.")
        st.button("Load correct example", on_click=load_example, args=("Colon adenocarcinoma",), width="stretch")
    with mistake, st.container(border=True, key="pv_case_mistake"):
        st.markdown("**Lung squamous cell carcinoma**")
        st.caption("The model predicts lung adenocarcinoma. The overlay visualizes evidence for that incorrect prediction.")
        st.button("Load misclassified example", on_click=load_example, args=("Lung squamous cell carcinoma",), width="stretch")
    st.html('<div class="pv-guide-link"><a href="#analysis">Back to image analysis</a></div>')


def show_reference():
    stats = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))["test"]
    st.html("""
        <section class="pv-about" id="about">
          <p class="pv-eyebrow">About PathoVision</p>
          <h2>From microscope image to model result</h2>
          <p class="pv-intro">PathoVision is a computer vision research project. Its custom convolutional neural network was trained on LC25000 microscope images of lung and colon tissue.</p>
          <div class="pv-explain">
            <article><h3>Prepare the image</h3><p>The dashboard reads a JPG or PNG and standardizes it to a 64 × 64 RGB input.</p></article>
            <article><h3>Classify the tissue</h3><p>The trained network scores five categories and selects the highest-scoring one.</p></article>
            <article><h3>Explain the choice</h3><p>Grad-CAM uses signals inside the model’s last convolution layer to create a spatial overlay.</p></article>
          </div>
        </section>
    """)
    with st.container(border=True, key="pv_validation"):
        accuracy, tested, macro = st.columns(3)
        accuracy.metric("Held-out accuracy", f"{stats['accuracy']:.2%}")
        tested.metric("Test images", f"{stats['n_images']:,}")
        macro.metric("Macro F1", f"{stats['macro_f1']:.4f}")
        st.caption("Image-level evaluation on LC25000. Patient-level and clinical performance remain unverified.")
    with st.expander("View the test confusion matrix"):
        st.image(str(ROOT / "results" / "confusion_matrix.png"), caption="Rows show true classes. Columns show predictions.")
    st.markdown("[LC25000 dataset paper](https://arxiv.org/abs/1912.12142)")


def show_header():
    picture = base64.b64encode((SAMPLES / "colonca4273.jpeg").read_bytes()).decode("ascii")
    st.html(f"""
        <div class="pv-masthead">
          <div class="pv-brand"><span aria-hidden="true">✣</span> PathoVision</div>
          <nav aria-label="Main navigation"><a href="#analysis">Image analysis</a><a href="#heatmap-guide">Heatmap guide</a><a href="#about">About the model</a></nav>
          <span class="pv-pill">Research demo</span>
        </div>
        <section class="pv-hero" aria-labelledby="pv-title">
          <div class="pv-hero-copy">
            <p class="pv-eyebrow">Digital histopathology</p>
            <h1 id="pv-title">Explore tissue under the microscope.</h1>
            <p>Classify microscope images of lung and colon tissue and see which regions supported each prediction.</p>
            <a class="pv-action" href="#analysis">Explore the analysis</a>
          </div>
          <figure>
            <img src="data:image/jpeg;base64,{picture}" alt="Pink and purple stained colon tissue under a microscope">
            <figcaption>Colon tissue · LC25000 sample</figcaption>
          </figure>
        </section>
        <div class="pv-section-lead" id="analysis">
          <h2>Image analysis</h2>
          <p>Choose a built-in tissue sample or open your own JPG or PNG.</p>
        </div>
    """)


def select_source():
    st.subheader("Image source", anchor=False)
    source = st.radio("Source", ["Built-in sample", "Your image"], label_visibility="collapsed", horizontal=True, key="pv_source_type")
    if source == "Built-in sample":
        known = st.selectbox("Choose a tissue sample", list(EXAMPLES), key="pv_sample")
        filename, _ = EXAMPLES[known]
        return (SAMPLES / filename).read_bytes(), filename, known
    upload = st.file_uploader("Open a JPG or PNG", type=["jpg", "jpeg", "png"])
    st.caption("Your selected file is processed by the computer running Streamlit.")
    return (upload.getvalue(), upload.name, None) if upload else (None, "", None)


def main():
    st.set_page_config(page_title="PathoVision", page_icon="🔬", layout="wide")
    st.html(ROOT / "ui.css")
    show_header()

    left, right = st.columns([2, 1], gap="medium")
    with right, st.container(border=True, key="pv_source"):
        contents, filename, known = select_source()

    output = None
    with left, st.container(border=True, key="pv_comparison"):
        st.subheader("Image comparison", anchor=False)
        if filename:
            st.caption(filename)
        if contents is None:
            st.info("Open a JPG or PNG to start the analysis.")
        else:
            try:
                with st.spinner("Analyzing tissue image…"):
                    output = run_inference(contents)
                show_images(output)
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
                st.error(f"Analysis could not be completed. {error}")
    if output:
        with right, st.container(border=True, key="pv_prediction"):
            show_prediction(output, filename, known)
    show_heatmap_guide()
    show_reference()


main()
