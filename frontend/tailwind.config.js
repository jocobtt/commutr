/** @type {import('tailwindcss').Config} */
export default {
  content: {
    files: [
      "./index.html",
      "./src/**/*.{js,ts,jsx,tsx}",
    ],
  },
  theme: {
    extend: {
      colors: {
        metro: {
          silver: '#919D9D',
          blue: '#0896D7',
          orange: '#ED8B00',
          red: '#E51937',
          green: '#00B251',
          yellow: '#FFD100',
        },
      },
    },
  },
}
