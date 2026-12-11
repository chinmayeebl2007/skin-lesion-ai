import { createContext, useContext } from "react";

export const DashboardState = createContext(null);

export function useDashboardState() {
  return useContext(DashboardState);
}
