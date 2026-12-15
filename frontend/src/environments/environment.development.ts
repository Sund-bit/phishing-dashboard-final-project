// Development (`npm start` on port 4200): call the PHP backend directly on port 5000.
// This is a cross-origin request, so it also exercises the API's CORS rules.
export const environment = {
  production: false,
  apiBase: 'http://localhost:5000'
};
