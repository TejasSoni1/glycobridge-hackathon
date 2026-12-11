/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#FAF9F6',
        surface: '#FFFFFF',
        ink: { DEFAULT: '#141413', 60: '#57534E', 35: '#A8A29E' },
        hairline: '#E5E2DC',
        danger: { DEFAULT: '#B91C1C', tint: '#F8EEED' },
        teal: { DEFAULT: '#0F766E', hover: '#115E59', tint: '#EEF5F4', border: '#B9DBD6' },
      },
      fontFamily: {
        display: ['Newsreader', 'Georgia', 'serif'],
        sans: ['"IBM Plex Sans"', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      borderRadius: { card: '12px', control: '8px' },
      boxShadow: {
        quiet: '0 1px 2px rgba(20,20,19,0.04)',
        overlay: '0 8px 24px rgba(20,20,19,0.10)',
        drawer: '-1px 0 0 #E5E2DC, -16px 0 40px rgba(20,20,19,0.08)',
      },
      transitionTimingFunction: { out: 'cubic-bezier(0.22,1,0.36,1)' },
      maxWidth: { prose: '640px' },
    },
  },
  plugins: [],
};
