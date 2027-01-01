// Public links and facts about Maaz shown around the chat. Every fact is on the portfolio page
// that it links to; change it there first.

export const PORTFOLIO_URL = "https://necromancer14.github.io/maazmahmoodfazal-portfolio/";
export const CV_URL = `${PORTFOLIO_URL}assets/Maaz_Mahmood_Fazal_CV.pdf`;
// CONTACT_URL in backend/app/agents/research.py. Module 7 replaces it with the request form.
export const CONTACT_URL = `${PORTFOLIO_URL}#contact`;
// Both also in STUB_MESSAGES in backend/app/graph/harness.py.
export const GITHUB_URL = "https://github.com/Necromancer14";
export const INVOICE_DESK_URL = "https://invoice-desk-ct8w.onrender.com";
// Also in backend/content/extra.md.
export const WORKBAY_DEMO_URL = "https://workbay-demo.pages.dev";
// The only addresses that become links inside an answer's text, with the text of the link.
export const ANSWER_LINKS: ReadonlyMap<string, string> = new Map([
  [CONTACT_URL, "contact Maaz"],
  [GITHUB_URL, "GitHub profile"],
  [INVOICE_DESK_URL, "Invoice Desk demo"],
  [WORKBAY_DEMO_URL, "Workbay demo"],
]);

export const SAMPLE_JOB = `AI Engineer, Agentic Systems

Requirements:
- 4+ years in software or automation
- Hands-on LangGraph
- Azure AI Foundry in production
- Strong Python
- Arabic and English
- Production voice agents`;

// Only questions for the specialists that work. github, invoice and contact are still stubs in
// backend/app/agents.yaml (a fixed reply with a link): add a starter when their module lands.
export const STARTERS = [
  "What did Maaz build at TELUS?",
  "What has Maaz put into production on Azure?",
  "How does Maaz keep AI agents under control?",
];

// Where a visitor's choice of dark or light is kept in their browser (the portfolio's key name).
export const THEME_KEY = "theme";
