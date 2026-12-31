import localFont from "next/font/local";
import type { ReactNode } from "react";

import { THEME_KEY } from "../lib/site";
import "./globals.css";

// The portfolio's own font file (a variable font: weight and width).
const archivo = localFont({
  src: "./fonts/archivo.woff2",
  weight: "100 900",
  declarations: [{ prop: "font-stretch", value: "62% 125%" }],
  variable: "--font-archivo",
});

export const metadata = {
  title: "Maaz Mahmood Fazal, AI Engineer: check a job against real work",
  description:
    "Paste a job description or ask a question. Answers come from Maaz's public portfolio and code, with links to the sources.",
};

// Runs before the first paint, so a visitor who chose light never sees a dark flash.
const RESTORE_THEME = `try{var t=localStorage.getItem("${THEME_KEY}");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" data-theme="dark" className={archivo.variable} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: RESTORE_THEME }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
