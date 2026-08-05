import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RAG System",
  description:
    "Local document intelligence. Upload PDFs, DOCX, TXT, or MD files and ask questions with answers grounded in your documents, complete with source citations.",
  icons: { icon: "/icon.svg" },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased font-sans">{children}</body>
    </html>
  );
}
