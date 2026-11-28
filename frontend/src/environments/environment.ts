/**
 * Adresse de l'API en production (image Docker) : nginx relaie /api vers le conteneur de l'API.
 * En développement (npm start), c'est environment.development.ts qui est utilisé.
 */
export const environment = {
  apiUrl: '/api',
};
