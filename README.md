# Anime Finder (Vercel)

Runs an 8-bit compressed copy of Haruka Tagger (Apache-2.0) on a Vercel function. Results may be less accurate than the full model. Not yet tested with the real model.

## Deploy from the browser
1. The code is already in this repository.
2. On vercel.com choose Add New > Project and import the repository.
3. Deploy. The build downloads about 835 MB and compresses it to fit the 500 MB limit.
4. Open the link and try an image.

## If it fails
Copy the build log (deploy errors) or the runtime log (errors after upload). Hobby keeps runtime logs for 1 hour.
An out-of-memory error means the model doesn't fit in 2 GB as written.
