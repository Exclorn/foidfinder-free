# Anime Finder (Vercel)

Runs Haruka Tagger (Apache-2.0) on a Vercel function. Not yet tested with the real model.

## Deploy from the browser
1. The code is already in this repository.
2. On vercel.com choose Add New > Project and import the repository.
3. Before deploying, add the environment variable `VERCEL_SUPPORT_LARGE_FUNCTIONS` = `1`.
4. Deploy. The build downloads about 835 MB, so give it a while.
5. Open the link and try an image.

## If it fails
Copy the build log (deploy errors) or the runtime log (errors after upload). Hobby keeps runtime logs for 1 hour.
An out-of-memory error means the model doesn't fit in 2 GB as written.
