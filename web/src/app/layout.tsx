import type { Metadata } from "next";
import { Geist, Geist_Mono, Noto_Serif_JP } from "next/font/google";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });
const notoSerifJp = Noto_Serif_JP({ variable: "--font-noto-serif-jp", weight: ["600", "900"], preload: false });

export const metadata: Metadata = {
  title: "Kagami 鏡 · anime scene search",
  description: "Search anime scenes by description or screenshot.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} ${geistMono.variable} ${notoSerifJp.variable} font-sans antialiased`}>
        {children}
      </body>
    </html>
  );
}
