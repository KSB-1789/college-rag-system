import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "File RAG Assistant",
  description: "Q&A over your documents",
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
