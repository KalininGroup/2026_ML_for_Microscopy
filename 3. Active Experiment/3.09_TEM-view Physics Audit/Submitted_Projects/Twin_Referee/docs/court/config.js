/* Where this page asks Claude. Empty: the ask box only searches the record, as before.
   To switch Claude on, deploy the small server in proxy/ (see proxy/README.md) and put its address here, for example
   "https://twin-referee-ask.vercel.app/api/ask". The address is public; the API key stays on that server and never reaches this page. */
window.ASK_ENDPOINT = "https://microscopy-challenge-3-9.vercel.app/api/ask";
