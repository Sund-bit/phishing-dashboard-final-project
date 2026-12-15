// Production build (Docker / Nginx): the API is called on the same origin, and Nginx
// forwards /api/* to the PHP backend container.
export const environment = {
  production: true,
  apiBase: ''
};
