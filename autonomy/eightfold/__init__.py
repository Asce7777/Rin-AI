"""Direct job applications on Eightfold career sites (Lockheed Martin, Northrop Grumman).

One straight path, shared by every employer on the platform:

    queue a job  ->  open its apply form in Rin's signed-in browser  ->  answer from
    your saved facts  ->  submit  ->  confirm the site's own success message.

Rin pauses, and says exactly why, only when she genuinely needs you:
  * the employer account is signed out,
  * a required question has no saved answer (she never invents one),
  * the employer shows certification text you have not accepted yet.

Modules
    tenants   employer records and job URL handling
    api       public job search / posting details
    facts     your saved answers, contact details, resume and signing authorization
    answers   question -> answer rules (facts only)
    form      live form snapshot and field filling
    browser   Rin's own Chrome profile, sign-in detection, sign-in window
    account   what the signed-in account already has: applications and their status
    store     the application queue, per-job progress and history
    apply     the application run itself
    worker    drains the queue
    match     how well a posting fits you (degree/experience rules + local model)
    scout     auto-apply: find new postings, score them, queue the matches
"""
