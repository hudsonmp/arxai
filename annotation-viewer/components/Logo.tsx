export default function Logo({ className = "" }: { className?: string }) {
  return (
    <div className={`flex flex-col items-center ${className}`}>
      {/* Main arXai text with stylized X */}
      <div className="relative flex items-center justify-center mb-4">
        <span className="text-7xl font-normal text-gray-600 tracking-tight">
          ar
        </span>
        {/* Stylized X - thick intertwined rounded lines forming a knot */}
        <svg
          width="80"
          height="80"
          viewBox="0 0 80 80"
          className="mx-2"
          xmlns="http://www.w3.org/2000/svg"
        >
          {/* Bottom-right to top-left line - full path (goes under in center) */}
          <path
            d="M 60 20 Q 40 40, 20 60"
            stroke="#4285F4"
            strokeWidth="12"
            strokeLinecap="round"
            fill="none"
          />
          {/* Top-left to bottom-right line - split into two parts to go over */}
          {/* First part: top-left to center */}
          <path
            d="M 20 20 Q 30 30, 35 35"
            stroke="#4285F4"
            strokeWidth="12"
            strokeLinecap="round"
            fill="none"
            style={{ filter: 'drop-shadow(0 2px 4px rgba(0,0,0,0.25))' }}
          />
          {/* Second part: center to bottom-right (goes over the other line) */}
          <path
            d="M 45 45 Q 55 55, 60 60"
            stroke="#4285F4"
            strokeWidth="12"
            strokeLinecap="round"
            fill="none"
            style={{ filter: 'drop-shadow(0 2px 4px rgba(0,0,0,0.25))' }}
          />
        </svg>
        <span className="text-7xl font-normal text-gray-600 tracking-tight relative">
          ai
          {/* Magnifying glass above the dot of 'i' */}
          <svg
            width="20"
            height="20"
            viewBox="0 0 20 20"
            className="absolute -top-2 -right-2"
            xmlns="http://www.w3.org/2000/svg"
          >
            <circle
              cx="8"
              cy="8"
              r="5"
              stroke="#87CEEB"
              strokeWidth="2"
              fill="none"
            />
            <line
              x1="12"
              y1="12"
              x2="16"
              y2="16"
              stroke="#87CEEB"
              strokeWidth="2"
              strokeLinecap="round"
            />
          </svg>
        </span>
      </div>
      
      {/* Icons below */}
      <div className="flex items-center gap-5 mt-3">
        {/* Open book icon */}
        <svg
          width="26"
          height="26"
          viewBox="0 0 24 24"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
        >
          <path
            d="M4 19.5C4 18.837 4.263 18.201 4.732 17.732L12 10.464L19.268 17.732C19.737 18.201 20 18.837 20 19.5V4.5C20 3.67157 19.3284 3 18.5 3H5.5C4.67157 3 4 3.67157 4 4.5V19.5Z"
            stroke="#4285F4"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path
            d="M12 10.464V3"
            stroke="#4285F4"
            strokeWidth="2"
            strokeLinecap="round"
          />
        </svg>
        
        {/* Globe icon */}
        <svg
          width="26"
          height="26"
          viewBox="0 0 24 24"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
        >
          <circle
            cx="12"
            cy="12"
            r="10"
            stroke="#20B2AA"
            strokeWidth="2"
          />
          <path
            d="M2 12H22"
            stroke="#20B2AA"
            strokeWidth="2"
          />
          <path
            d="M12 2C14.5 6 16.5 10 17 12C16.5 14 14.5 18 12 22C9.5 18 7.5 14 7 12C7.5 10 9.5 6 12 2Z"
            stroke="#20B2AA"
            strokeWidth="2"
          />
        </svg>
      </div>
    </div>
  );
}
