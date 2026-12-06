//! Volume-fraction coupling between peridynamic (PD) material points and a
//! compressible finite-volume flow solver.
//!
//! Design: the flow solver covers the whole domain. PD points occupy flow cells
//! only through a solid volume fraction deposited from the points; all gas flow,
//! including flow through the porous solid, is solved by the flow tier. The PD
//! tier solves solid mechanics and solid heat conduction and receives
//! interphase drag, the pressure-gradient force and interphase heat transfer;
//! the flow tier receives the equal-and-opposite sources.
//!
//! Modules are added by the coupling ladder described in the repository README.
#![forbid(unsafe_code)]
