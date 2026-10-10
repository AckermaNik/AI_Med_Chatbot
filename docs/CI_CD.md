# CI/CD walkthrough

CI (continuous integration) checks each change automatically. CD (continuous
deployment) publishes a passing change to your hosting service.

## What this repository runs

The workflow in `.github/workflows/ci.yml` runs on pushes, pull requests, and
manual requests from GitHub's Actions tab:

1. **Backend tests** installs Python 3.11 dependencies and runs every test in
   `backend/tests`. A downloadable XML report is saved even when tests fail.
2. **Frontend checks** installs the exact packages from the npm lockfile,
   runs ESLint, and builds the production frontend. The build is saved as a
   downloadable `frontend-dist` artifact.
3. **Docker builds** runs after both checks succeed and builds both production
   images. Images are validated but are not uploaded to a registry.

The first two jobs run in parallel. A failing job makes the workflow red. New
commits cancel an older run for the same branch. CI needs no deployment secrets,
Gemini API key, or running database for the existing tests.

These tests cover isolated logic and curated data, not a live end-to-end chat,
database migration, or deployment health check. Passing CI does not validate
medical accuracy. The backend requirements use version ranges, so Python
dependency resolution can change between runs.

## Watch your first run

1. Commit and push the workflow, this guide, and the `render.yaml` change to GitHub.
2. Open the repository's **Actions** tab and select **CI**.
3. Open the latest run to see its jobs; select a job and then a step to read logs.
4. Find downloadable reports/builds under **Artifacts** on the run page.
5. After the workflow is on the default branch, use **Run workflow** for a manual run.

For a visible failure demonstration, make a temporary branch, change an expected
value in an existing test, and push it. Watch **Backend tests** fail and **Docker
builds** skip. Restore the test and push again to see the checks turn green.
Do not merge the deliberately failing change.

For merge protection, configure a GitHub branch ruleset for your default branch
and require **Backend tests**, **Frontend checks**, and **Docker builds**.
The workflow itself does not prevent someone from merging a failed change.

## Connect continuous deployment

The existing Render blueprint now sets `autoDeployTrigger: checksPass`.
After that blueprint change is synced to your Render service, Render waits for
the linked branch's CI checks before automatically deploying new commits.
For a service created manually, set **Auto-Deploy → After CI Checks Pass** in
its Render settings instead. Verify the service is linked to your intended
deployment branch and has its database and Gemini settings configured.

Render builds and deploys the backend itself, then uses `/api/health` for its
configured health check. Check the Render dashboard for deployment completion;
a green GitHub workflow alone does not mean the deployment succeeded.

This change prepares the repository configuration; it does not sync a live
Render blueprint or deploy anything from your computer. Frontend hosting on
Vercel remains controlled by your Vercel project settings; this workflow checks
and packages the frontend but does not deploy it or gate Vercel deployments.

References: [GitHub workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax),
[running workflows manually](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow),
[Render deployment triggers](https://render.com/docs/deploys), and
[Render blueprint fields](https://render.com/docs/blueprint-spec).
