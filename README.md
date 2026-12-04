# Anime Finder (Vercel)

Runs Haruka Tagger on a Vercel function's CPU using foidfinder's own compressed weights ([alpindale/haruka-compressed](https://huggingface.co/alpindale/haruka-compressed), Apache-2.0). `engine.py` is a NumPy rewrite of [foidfinder](https://github.com/AlpinDale/foidfinder)'s WebGPU engine (Apache-2.0). The page styling comes from foidfinder; see LICENSE-foidfinder.

## Deploy from the browser
1. The code is already in this repository.
2. On vercel.com choose Add New > Project and import the repository.
3. Deploy. The build downloads about 190 MB.
4. Open the link and try an image.

## If it fails
Copy the build log (deploy errors) or the runtime log (errors after upload). Hobby keeps runtime logs for 1 hour.
An out-of-memory error means the model doesn't fit in 2 GB as written.

The Colab notebook runs the original uncompressed model.
