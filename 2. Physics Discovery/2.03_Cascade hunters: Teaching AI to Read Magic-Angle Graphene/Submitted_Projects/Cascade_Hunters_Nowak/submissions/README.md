# Submissions

One CSV per team, one row per test pseudo-experiment (240 rows):

```
id,theta,eps,w0w1,theta_sigma,eps_sigma,w0w1_sigma
pe_XXXX,1.06,6,0.8,0.01,0.7,0.05
```
- `pe_XXXX` stands for a test id; the numbers are only an illustration of the format.
- `theta` in degrees, `eps` the dielectric constant, `w0w1` the tunnelling ratio. Grid values are not required: any number is accepted.
- The sigma columns are optional. Without them, no coverage score is given.

**How to submit:** through the form https://forms.gle/fUJh65WQHAHHuTGy5, during the hackathon. The form asks for your team, the CSV (a public link, or pasted as text), a short description of the method and, **required**, a link to a public repository with code that reproduces your submission (with a README that says how to run it). Each submission is checked for format automatically; we score your latest valid Task 2 submission.

For the real experiments, add a short note to your write-up (or a second CSV with `dataset, panel, theta, eps, w0w1, ...` and sigmas): the best-matching parameters and how sure you are.

`baseline_dev.csv` is the baseline on the dev split, as an example of the format.
