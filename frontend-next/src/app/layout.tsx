import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RAG System",
  description: "Upload documents, ask questions, get cited answers",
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
