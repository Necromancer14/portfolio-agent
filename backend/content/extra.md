# Extra facts


## Known gaps

- Maaz has not built a production voice agent.
- Maaz has not yet shipped production PII masking.
- Maaz has not worked on machine learning specific tools.
- Maaz has not run Kubernetes or Helm in production. He ran Invoice Desk on Azure Kubernetes Service (AKS) as a short hands-on exercise with synthetic data and one test run, then deleted the cluster. The live product does not run on Kubernetes.
- Workbay is Maaz's own project, built with Claude Code and tested with synthetic data. There is a public demo at https://workbay-demo.pages.dev, but the full platform isn't deployed. It is own-project experience, not production experience. Workbay's code is TypeScript, not Python. The code is private, and Maaz is happy to walk through it on a call.
- The Workbay demo is a static copy of the portal with made-up data, on Cloudflare Pages. It has no sign-in, no uploads and no real AI calls, and it works best on a computer. The numbers in the demo and its launch video are made up, not results.
- In Workbay, whoever starts a run or answers its question can't approve it. A small team can switch this off, and those approvals are marked. Above a set amount, two different people must approve. The database enforces who may approve. It does not re-run the invoice rules; the runtime does.
- Two things are called Invoice Desk. The product is Maaz's live Saudi e-invoice review product, with its own public demo on Render at https://invoice-desk-ct8w.onrender.com and a test set of 92 synthetic invoices. The invoice agent inside Workbay is a separate build that shares the name, with a test set of 95 synthetic invoices. The 5,387 unit, 222 Playwright browser and 737 database security tests are Workbay's.
- Maaz used these skills in Workbay, his own project: human-in-the-loop design, segregation of duties, audit trails, row-level security, concurrency control and Cloudflare Pages.
- In production at Oz, a person approves every certificate that Maaz's certificate of insurance agent prepares, and an audit trail is kept.

#### Totals

Over six years, Maaz has automated 100+ business processes across 30+ projects.

#### Availability and interviews

Maaz can join on 15 days' notice.

Maaz prefers to interview online first. Once he has a job offer, he can travel wherever needed.
