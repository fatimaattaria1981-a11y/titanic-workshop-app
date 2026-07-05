# Deploying the Titanic Workshop App to Render.com

This gives you one permanent link (like `https://titanic-workshop.onrender.com`)
that works on any device, anywhere, anytime — no laptop required, no Wi-Fi
matching, no firewall settings.

The app is already configured for this (it uses `gunicorn` and reads the
`PORT` Render provides automatically). You just need to get the code onto
Render — the easiest way is via GitHub.

---

## Step 1: Put this project on GitHub

If you don't already have a GitHub account, make one free at https://github.com

1. Go to https://github.com/new
2. Name the repository `titanic-workshop-app`
3. Keep it **Public** (Render's free tier needs this, unless you pay)
4. Click **Create repository**
5. On the next page, click **"uploading an existing file"**
6. Drag in every file/folder from this `titanic_workshop_app` folder
   (`app.py`, `requirements.txt`, `Procfile`, `README.md`, `templates/`, `static/`)
7. Scroll down, click **Commit changes**

## Step 2: Create a Render account

1. Go to https://render.com
2. Sign up (you can sign up directly with your GitHub account — this also
   makes Step 3 easier)

## Step 3: Create a new Web Service

1. On the Render dashboard, click **New +** → **Web Service**
2. Connect your GitHub account if prompted, then select the
   `titanic-workshop-app` repository
3. Fill in these settings:
   - **Name:** `titanic-workshop` (or anything you like — this becomes part
     of your URL)
   - **Region:** pick the one closest to you
   - **Branch:** `main`
   - **Runtime:** `Python 3`
   - **Build Command:**
     ```
     pip install -r requirements.txt
     ```
   - **Start Command:**
     ```
     gunicorn app:app --timeout 120
     ```
   - **Instance Type:** `Free`
4. Click **Create Web Service**

## Step 4: Wait for it to deploy

Render will install everything and start your app. This takes 2-5 minutes
the first time. You'll see live logs — look for:
```
✅ Fresh model trained.
✅ Model ready.
```

Once it says **"Live"** at the top, your app is ready.

## Step 5: Get your link

Render shows your URL at the top of the page, e.g.:
```
https://titanic-workshop.onrender.com
```

That's it — share that link anywhere: WhatsApp, email, printed on a
workshop handout. It works on any phone, laptop, or tablet, with no setup
needed on their end.

---

## Notes on the Free Tier

- Free Render services **go to sleep** after 15 minutes of no traffic. The
  first person to open the link after it's been idle will wait ~30-50
  seconds for it to "wake up" — this is normal, not a bug. After that it's
  fast for everyone.
- For a live workshop, it's a good idea to open the link yourself 2-3
  minutes before you start, so it's already awake for your students.
- If you update your code later, just upload the changed files to the same
  GitHub repository — Render automatically redeploys.

## If something goes wrong

Render's **Logs** tab (left sidebar of your service page) shows exactly
what's happening — if the deploy fails, the error will be there. Feel free
to screenshot it and share it, and we can debug from there, exactly like we
did locally.
