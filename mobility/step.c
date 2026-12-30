// Training accelerator for the frozen plant only. Same MuJoCo time step,
// servo envelope and non-regenerative bus as workbench/power.py.
#include <mujoco/mujoco.h>
#include <math.h>

static void solve(const mjModel *m, mjData *d, double *target, const double *increment, const double *enabled,
          const int *tips, double *switches, double *summary, double *walls, int stride) {
    for(int j=0;j<20;j++) {
        double work[5]={0}, torque[15], linear=0, copper=0;
        for(int i=0;i<15;i++) {
            target[i]+=increment[i+j*stride];
            double v=d->qvel[6+i];
            double request=35*(target[i]-d->qpos[7+i])-.65*v;
            double limit=2.5*(1-fmin(1.,fmax(0.,(request<0?-v:v)/6)));
            torque[i]=fmin(limit,fmax(-limit,request));
            linear+=fmax(torque[i]*v,0)/.8;
            copper+=6*(torque[i]/2.5)*(torque[i]/2.5);
        }
        double scale=linear+copper>87 ? 174/(linear+sqrt(linear*linear+348*copper)):1;
        for(int i=0;i<15;i++) {
            double t=d->ctrl[i]=torque[i]*scale*enabled[i];
            work[i/3]+=.001*t*d->qvel[6+i];
            summary[0]+=.001*(.2+fmax(t*d->qvel[6+i],0)/.8+6*(t/2.5)*(t/2.5));
        }
        mj_step(m,d);
        for(int axis=0;axis<2;axis++) {
            const double *R=d->xmat+9;
            summary[2+3*j+axis]=R[axis]*d->qvel[0]+R[axis+3]*d->qvel[1];
        }
        summary[4+3*j]=d->qvel[5];
        summary[62+3*j]=d->subtree_com[5];
        summary[63+3*j]=1;
        summary[64+3*j]=d->xpos[5]-.05;
        for(int k=0;k<5;k++) {
            const int g=tips[k];
            summary[64+3*j]=fmin(summary[64+3*j],d->geom_xpos[3*g+2]-m->geom_size[3*g]-fabs(d->geom_xmat[9*g+8])*m->geom_size[3*g+1]);
        }
        for(int i=0;i<d->ncon;i++) {
            const mjContact *c=&d->contact[i];
            double f[6];
            mj_contactForce(m,d,i,f);
            if(f[0]<=1e-8) continue;
            if(!c->geom[0]||!c->geom[1]) summary[63+3*j]=0;
            summary[1]=fmax(summary[1],-c->dist);
            for(int k=0;k<5;k++) {
                int tip=tips[k];
                if(c->geom[0]!=tip && c->geom[1]!=tip) continue;
                switches[k]=1;
                int surface=c->geom[0]==tip?c->geom[1]:c->geom[0];
                for(int w=0;w<4;w++) if(tips[5+w]==surface) {
                    double *out=walls+(j*4+w)*3;
                    int b=m->geom_bodyid[tip];
                    const double *v=d->cvel+6*b;
                    double rv[3],x[3],tangent[3];
                    mju_sub3(x,c->pos,d->subtree_com+3);
                    mju_cross(rv,v,x);
                    mju_addTo3(rv,v+3);
                    mju_addScl3(tangent,rv,c->frame,-mju_dot3(rv,c->frame));
                    out[0]+=f[0];
                    out[1]=fmax(out[1],mju_norm3(tangent));
                    out[2]+=work[k];
                }
            }
        }
    }
}


void tick(const mjModel *m, mjData *d, double *target, const double *increment, const double *enabled,
          const int *tips, double *switches, double *summary, double *walls) {
    solve(m,d,target,increment,enabled,tips,switches,summary,walls,0);
}

void profile(const mjModel *m, mjData *d, double *target, const double *increment, const double *enabled,
             const int *tips, double *switches, double *summary, double *walls) {
    solve(m,d,target,increment,enabled,tips,switches,summary,walls,15);
}
