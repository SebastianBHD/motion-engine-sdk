import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Motion Puppet — Phase 1",
  description: "Real-time webcam motion capture retargeted onto a 3D mannequin. Runs fully in the browser.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
