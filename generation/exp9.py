import sys
import subprocess
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'diffusers', 'transformers', 'accelerate', 'gradio', 'clean-fid', 'safetensors'])

import torch
import gradio as gr
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from PIL import Image
from IPython.display import display
from google.colab import files
from diffusers import StableDiffusionPipeline
from cleanfid import fid

if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Colab')
pipe = StableDiffusionPipeline.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5', torch_dtype=torch.float16, use_safetensors=True).to('cuda')
if pipe.safety_checker is None:
    raise RuntimeError('Safety checker unavailable')

def generate_image(prompt):
    if not prompt.strip():
        return None, 'Enter a prompt'
    result = pipe(prompt, num_inference_steps=25, guidance_scale=7.5)
    flags = result.nsfw_content_detected
    if flags is None or flags[0]:
        return None, 'Image blocked by safety filter'
    return result.images[0], 'Image generated successfully'

image, status = generate_image('A cute orange cat sitting under a tree, cartoon illustration, bright colors')
print(status)
if image is not None:
    display(image)
    image.save('generated_cat.png')

print('Upload real cat reference images')
uploaded = files.upload()
with TemporaryDirectory() as folder:
    real = Path(folder) / 'real_images'
    generated = Path(folder) / 'generated_images'
    real.mkdir()
    generated.mkdir()
    for i, content in enumerate(uploaded.values()):
        try:
            Image.open(BytesIO(content)).convert('RGB').save(real / f'{i}.png')
        except (OSError, ValueError):
            print('Skipping invalid image')
    prompts = ['A realistic orange cat sitting in a garden', 'A realistic white cat playing with a ball', 'A realistic black cat sitting near a window', 'A realistic kitten sleeping on a sofa', 'A realistic cat sitting under a tree']
    for i, prompt in enumerate(prompts):
        image, status = generate_image(prompt)
        if image is not None:
            image.save(generated / f'{i}.png')
    real_count = len(list(real.glob('*.png')))
    generated_count = len(list(generated.glob('*.png')))
    print('Real images:', real_count, 'Generated images:', generated_count)
    if real_count >= 2 and generated_count >= 2:
        print('FID:', fid.compute_fid(str(real), str(generated), mode='clean'))
    else:
        print('Not enough images for FID')

with gr.Blocks() as demo:
    prompt = gr.Textbox(label='Prompt')
    button = gr.Button('Generate Image')
    image = gr.Image(label='Generated Image')
    status = gr.Textbox(label='Status')
    button.click(generate_image, inputs=prompt, outputs=[image, status])
demo.launch(share=True)
