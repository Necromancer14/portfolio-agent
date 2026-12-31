// Public links and facts about Maaz shown around the chat. Every fact is on the portfolio page
// that it links to; change it there first.

export const PORTFOLIO_URL = "https://necromancer14.github.io/maazmahmoodfazal-portfolio/";
export const CV_URL = `${PORTFOLIO_URL}assets/Maaz_Mahmood_Fazal_CV.pdf`;
// CONTACT_URL in backend/app/agents/research.py. Module 7 replaces it with the request form.
export const CONTACT_URL = `${PORTFOLIO_URL}#contact`;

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
